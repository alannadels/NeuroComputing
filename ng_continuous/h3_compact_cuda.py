"""Small CUDA operations for H3. Uses the NVRTC library included in CUDA PyTorch."""
import ctypes as C
from pathlib import Path
import sys
import torch

SOURCE = r"""
// Preserve the native MaxPool's argmax (including tied maxima). The message
// is zero for an inactive winner. One byte holds its 2x2 route or sentinel 4.
extern "C" __global__ void pack(const float *y, const long long *idx,
                                 unsigned char *route, int w, int len) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < len) {
        int pos = (int)idx[i];
        route[i] = y[i]>0 ? (((pos/w)&1)*2 + (pos&1)) : 4;
    }
}

// Each pooled pixel owns a disjoint 2x2 window. Gather, unpool and apply
// the ReLU gate at once. There are no overlapping scatter destinations.
extern "C" __global__ void expand(const float *dy, const unsigned char *route,
             const long long *ids, float *dx, int c, int h, int w, int len) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=len) return;
    int span = c*h*w;
    int r = route[ids[i/span]*span+i%span];
    float d = dy[i];
    int j = (i/w)*(4*w)+2*(i%w);
    dx[j]     = r==0 ? d : 0.f;
    dx[j+1]   = r==1 ? d : 0.f;
    dx[j+2*w] = r==2 ? d : 0.f;
    dx[j+2*w+1] = r==3 ? d : 0.f;
}

// A warp ballot gives the sorted nonzero indices for batches of at most 32.
// All warps test the same 32 probabilities. Only admitted rows are divided.
extern "C" __global__ void admit(const float *p, const float *u, const float *s,
            long long *ids, float *out, int *count, int n, int width) {
    int lane = threadIdx.x & 31;
    unsigned mask = __ballot_sync(0xffffffff, lane<n && u[lane]<p[lane]);
    int row = blockIdx.x;
    if (!row && !threadIdx.x) *count = __popc(mask);
    if (!(mask & (1u<<row))) return;
    int dst = __popc(mask & ((1u<<row)-1));
    if (!threadIdx.x) ids[dst] = row;
    float denom = p[row];
    for (int i=threadIdx.x; i<width; i+=blockDim.x)
        out[dst*width+i] = s[row*width+i]/denom;
}
"""

def checked(status):
    if status:
        raise RuntimeError(f"CUDA or NVRTC returned status {status}")

class Kernels:
    def __init__(self):
        torch.empty(1,device='cuda')  # establish an active primary context on this thread
        if sys.platform=='win32':
            lib=Path(torch.__file__).parent/'lib'
            nv=C.WinDLL(str(next(p for p in lib.glob('nvrtc64_*.dll') if '.alt.' not in p.name)))
            self.cuda=C.WinDLL('nvcuda.dll')
        else:
            self.cuda=C.CDLL('libcuda.so.1')
            nv=C.CDLL('libnvrtc.so.12')
        major,minor=torch.cuda.get_device_capability()
        prog=C.c_void_p()
        checked(nv.nvrtcCreateProgram(C.byref(prog),SOURCE.encode(),b'h3.cu',0,None,None))
        try:
            opts=(C.c_char_p*1)(f'--gpu-architecture=sm_{major}{minor}'.encode())
            rc=nv.nvrtcCompileProgram(prog,1,opts)
            size=C.c_size_t()
            if rc:
                nv.nvrtcGetProgramLogSize(prog,C.byref(size))
                log=C.create_string_buffer(size.value)
                nv.nvrtcGetProgramLog(prog,log)
                raise RuntimeError(log.value.decode())
            checked(nv.nvrtcGetCUBINSize(prog,C.byref(size)))
            binary=C.create_string_buffer(size.value)
            checked(nv.nvrtcGetCUBIN(prog,binary))
        finally:
            nv.nvrtcDestroyProgram(C.byref(prog))
        self.module=C.c_void_p()
        checked(self.cuda.cuModuleLoadData(C.byref(self.module),binary))
        self.func={}
        for name in ['pack','expand','admit']:
            fun=C.c_void_p()
            checked(self.cuda.cuModuleGetFunction(C.byref(fun),self.module,name.encode()))
            self.func[name]=fun

    def launch(self,name,blocks,*args):
        values=[C.c_int(v) if isinstance(v,int) else C.c_void_p(v.data_ptr()) for v in args]
        ptrs=(C.c_void_p*len(values))(*(C.addressof(v) for v in values))
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        checked(self.cuda.cuLaunchKernel(self.func[name],blocks,1,1,256,1,1,0,stream,ptrs,None))

    def pack(self,y,idx):
        assert y.dtype==torch.float32 and idx.dtype==torch.long and y.is_contiguous() and idx.is_contiguous()
        route=torch.empty_like(y,dtype=torch.uint8)
        self.launch('pack',(y.numel()+255)//256,y,idx,route,y.size(3)*2,y.numel())
        return route

    def expand(self,signal,route,ids):
        k,c,h,w=signal.shape
        assert signal.is_contiguous() and signal.dtype==torch.float32 and ids.dtype==torch.long
        out=signal.new_empty((k,c,h*2,w*2))
        self.launch('expand',(signal.numel()+255)//256,signal,route,ids,out,c,h,w,signal.numel())
        return out


class Selector:
    """Static scratch for the tiny scoring path. The trunk still runs on exactly k rows."""
    def __init__(self,cuda,n,q):
        from .h3_power import power_admission
        from .h2 import proposal_size
        self.n=n
        self.x=torch.ones((n,2048),device='cuda')
        self.s=torch.ones_like(self.x)
        self.u=torch.zeros(n,device='cuda')
        self.ids=torch.empty(n,dtype=torch.long,device='cuda')
        self.y=torch.empty_like(self.s)
        self.count=torch.empty((),device='cuda',dtype=torch.int32)
        self.host=torch.empty((),dtype=torch.int32,pin_memory=True)
        def work():
            self.p=power_admission(proposal_size(self.x,self.s,False),q)
            cuda.launch('admit',n,self.p,self.u,self.s,self.ids,self.y,self.count,n,2048)
            self.host.copy_(self.count,non_blocking=True)
        st=torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                work()
        torch.cuda.current_stream().wait_stream(st)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=st):
            work()

    def run(self,x,s,rng):
        assert x.shape==self.x.shape and s.shape==(self.n,512,2,2)
        self.x.copy_(x)
        self.s.copy_(s.view(self.n,-1))
        torch.rand(self.n,out=self.u,generator=rng)
        self.graph.replay()
        # PyTorch needs a host size for the variable-shape convolution. One
        # wait for the count, with indices and scaled messages already ready.
        torch.cuda.current_stream().synchronize()
        k=self.host.item()
        return self.ids[:k],self.y[:k].view(k,512,2,2)

