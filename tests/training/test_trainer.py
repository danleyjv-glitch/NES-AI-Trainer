import torch
from computer_agent.training.trainer import SupervisedTrainer
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.training.dataset import DemonstrationDataset
from unittest.mock import MagicMock


def test_trainer_one_epoch(tmp_path):
    model = VisionActionTransformer()
    ds = MagicMock(spec=DemonstrationDataset)
    ds.__len__ = MagicMock(return_value=4)
    ds.__getitem__ = MagicMock(return_value=(
        torch.randn(3, 224, 224),
        torch.randint(0, 128, (128,)),
        torch.randint(0, 128, (64,)),
        torch.tensor([0, 0.5, 0.5]),
    ))
    trainer = SupervisedTrainer(device="cpu")
    losses = trainer.train(model, ds, epochs=1, lr=1e-4, save_dir=tmp_path)
    assert "total_loss" in losses
    assert len(losses["total_loss"]) > 0
