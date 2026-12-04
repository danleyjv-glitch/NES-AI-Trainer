from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from computer_agent.agent.model import VisionActionTransformer
from computer_agent.training.dataset import DemonstrationDataset


class SupervisedTrainer:
    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)

    def train(
        self,
        model: VisionActionTransformer,
        dataset: DemonstrationDataset,
        epochs: int = 10,
        lr: float = 1e-4,
        save_dir: Path | None = None,
        batch_size: int = 16,
    ) -> dict[str, list[float]]:
        save_dir = Path(save_dir) if save_dir else Path("training_output")
        checkpoint_dir = save_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        writer = SummaryWriter(log_dir=str(save_dir / "runs"))

        model = model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        action_type_loss_fn = nn.CrossEntropyLoss()
        coord_loss_fn = nn.MSELoss()

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )

        loss_history: dict[str, list[float]] = {
            "total_loss": [],
            "action_type_loss": [],
            "coord_loss": [],
        }

        global_step = 0
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_at_loss = 0.0
            epoch_coord_loss = 0.0
            num_batches = 0

            for batch in dataloader:
                screenshots, task_tokens, hist_tokens, targets = batch
                screenshots = screenshots.to(self.device)
                task_tokens = task_tokens.to(self.device)
                hist_tokens = hist_tokens.to(self.device)
                targets = targets.to(self.device)

                out = model(screenshots, task_tokens, hist_tokens)

                target_action_type = targets[:, 0].long()
                target_coords = targets[:, 1:3]

                at_loss = action_type_loss_fn(
                    out["action_type_logits"], target_action_type
                )
                c_loss = coord_loss_fn(out["click_coords"], target_coords)
                total = at_loss + 0.5 * c_loss

                optimizer.zero_grad()
                total.backward()
                optimizer.step()

                epoch_loss += total.item()
                epoch_at_loss += at_loss.item()
                epoch_coord_loss += c_loss.item()
                num_batches += 1
                global_step += 1

                writer.add_scalar("Loss/total", total.item(), global_step)
                writer.add_scalar("Loss/action_type", at_loss.item(), global_step)
                writer.add_scalar("Loss/coords", c_loss.item(), global_step)

            avg_loss = epoch_loss / max(num_batches, 1)
            avg_at = epoch_at_loss / max(num_batches, 1)
            avg_coord = epoch_coord_loss / max(num_batches, 1)

            loss_history["total_loss"].append(avg_loss)
            loss_history["action_type_loss"].append(avg_at)
            loss_history["coord_loss"].append(avg_coord)

            torch.save(
                model.state_dict(),
                checkpoint_dir / f"epoch_{epoch}.pth",
            )

        writer.close()
        return loss_history
