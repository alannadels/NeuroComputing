"""Local experiment imports only. The learning package has no checkout dependencies."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CIFAR = ROOT.parent / "NeuroComputing-cifar-clean"
sys.path[:0] = [str(ROOT / "resnet18"), str(ROOT / "recurrent-lif"), str(CIFAR)]
import local
import mobile
from train import RecurrentLIF
from compare_snn import LocalFF
from neuron_games.model import build_vgg8b
from neuron_games.data import Prep, build_loaders
from data import shd_file

