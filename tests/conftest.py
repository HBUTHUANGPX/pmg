import hashlib
from pathlib import Path
import subprocess

import pytest
import torch
from md_pmg.config import ModelConfig, Network
from md_pmg.skeleton import Skeleton
from md_pmg.features import MotionStatistics
from md_pmg.tokenizer import Tokenizer
from md_pmg.generator import Generator, Request


ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "infra/md-assets/robots/rx/rx_p2_27dof_1014/rx_p2_27dof_1014_nohead.urdf"
OFFICIAL_REVISION = "693f74d13b3d04a0a22ce127ee79c929dd89756b"
OFFICIAL_FILES = {
    "ardy/model/diffusion.py":
        "783122d3d2782043e956f106ac420d601fcfb653ae4d60e0937f9b41b9887d70",
    "ardy/model/autoencoder/transformer.py":
        "245a9041f67a26c38d307d55568427773a0e3da477cd0b827b0dae0b42e00407",
}


def pytest_addoption(parser):
    parser.addoption("--ardy-reference", metavar="PATH", default=None,
                     help="read-only ARDY checkout used by official parity tests")
    parser.addoption("--require-official", action="store_true", default=False,
                     help="fail instead of skip when --ardy-reference is absent")


@pytest.fixture(scope="session")
def official_checkout(pytestconfig):
    value = pytestconfig.getoption("--ardy-reference")
    required = pytestconfig.getoption("--require-official")
    if value is None:
        message = "official ARDY tests require explicit --ardy-reference PATH"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    root = Path(value).resolve()
    if not root.is_dir():
        pytest.fail(f"ARDY reference checkout is not a directory: {root}")
    revision = subprocess.run(
        ("git", "-C", str(root), "rev-parse", "HEAD"),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if revision != OFFICIAL_REVISION:
        pytest.fail(f"ARDY reference revision {revision} != {OFFICIAL_REVISION}")
    status = subprocess.run(
        ("git", "-C", str(root), "status", "--porcelain=v1",
         "--untracked-files=all", "--", *OFFICIAL_FILES),
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        pytest.fail(f"ARDY reference files are not clean:\n{status}")
    for relative, expected in OFFICIAL_FILES.items():
        path = root / relative
        if not path.is_file():
            pytest.fail(f"missing official reference file: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            pytest.fail(f"official reference hash mismatch for {relative}: {actual}")
    return root


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(2)
    torch.manual_seed(7)


@pytest.fixture
def config():
    return ModelConfig(tokenizer=Network(32, 2, 4, 64), root=Network(32, 2, 4, 64),
                       body=Network(32, 2, 4, 64))


@pytest.fixture
def skeleton():
    return Skeleton(URDF)


@pytest.fixture
def model(config):
    return Generator(config, Tokenizer(config), MotionStatistics())


@pytest.fixture
def motion_request():
    b, h, g, f = 2, 8, 12, 8
    history = torch.randn(b, h, 5)
    history[..., 1] = .65
    history[..., 3:] = torch.tensor((1., 0.))
    return Request(history, torch.randn(b, h//4, 64), torch.ones(b, h, dtype=torch.bool),
                   torch.zeros(b, g+f, 390), torch.zeros(b, g+f, 390, dtype=torch.bool),
                   torch.ones(b, g, dtype=torch.bool), torch.zeros(b, 2, 40, 40),
                   torch.zeros(b, 1, 4096), torch.ones(b, 1, dtype=torch.bool),
                   torch.tensor((1., 0.)).expand(b, 2))
