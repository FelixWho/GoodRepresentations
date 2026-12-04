import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import torch

from experiments.lewm.diagnostics import effective_rank
from experiments.lewm.loss import PerTimeStep
from experiments.lewm.run import UPSTREAM, config


class TestLeWM(unittest.TestCase):
    def test_custom_loss_treats_time_separately(self):
        z = torch.tensor([[[0.0], [2.0]], [[5.0], [7.0]]], requires_grad=True)
        loss = PerTimeStep(lambda batch: batch.var(dim=0, correction=0).mean())(z)
        self.assertEqual(loss.item(), 1.0)
        (gradient,) = torch.autograd.grad(loss, z)
        torch.testing.assert_close(gradient, torch.tensor([[[-0.5], [0.5]], [[-0.5], [0.5]]]))

    def test_effective_rank(self):
        z = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        self.assertEqual(effective_rank(z + 4), 2.0)
        self.assertEqual(effective_rank(z[:, :1].expand(-1, 2)), 1.0)
        self.assertEqual(effective_rank(torch.ones_like(z)), 0.0)


@unittest.skipUnless(find_spec("stable_pretraining"), "requires the LeWM environment")
class TestTwoRoomProtocol(unittest.TestCase):
    def test_training_and_planning_settings(self):
        train = config("train", "lewm")
        self.assertEqual((train.data.dataset.num_steps, train.history_size, train.num_preds), (4, 1, 1))
        self.assertEqual((train.data.dataset.frameskip, train.loader.batch_size, train.trainer.max_epochs),
                         (5, 128, 10))
        self.assertEqual((train.embed_dim, train.loss.sigreg.weight, train.loss.sigreg.kwargs.num_proj),
                         (192, 0.1, 1024))
        plan = config("eval", "tworoom")
        self.assertEqual((plan.solver.num_samples, plan.solver.topk, plan.solver.n_steps), (300, 30, 10))
        self.assertEqual((plan.plan_config.horizon, plan.plan_config.action_block,
                          plan.eval.goal_offset_steps, plan.eval.eval_budget), (5, 5, 25, 50))

    def test_four_frame_objective_and_gradients(self):
        import sys
        from unittest.mock import patch

        with patch.object(sys, "path", [str(UPSTREAM), *sys.path]):
            from third_party.lewm.train import lejepa_forward, SIGReg

        cfg = config("train", "lewm")
        batch, frames, dim = 5, 4, 3
        z = torch.randn(batch, frames, dim, requires_grad=True)
        a = torch.randn_like(z, requires_grad=True)
        regularizer = SIGReg(**cfg.loss.sigreg.kwargs)
        trainer = Mock(sigreg=regularizer)
        trainer.model.encode.return_value = {"emb": z, "act_emb": a}

        def predict(context, action):
            self.assertEqual(context.shape, (batch * 3, 1, dim))
            return context + action

        trainer.model.predict.side_effect = predict
        torch.manual_seed(42)
        output = lejepa_forward(trainer, {"action": a}, "fit", cfg)
        prediction = torch.stack([(z[:, t] + a[:, t] - z[:, t+1]).square().mean()
                                  for t in range(frames - 1)]).mean()
        penalties = []
        for t in range(frames):
            torch.manual_seed(42)  # The release shares directions across time.
            penalties.append(regularizer(z[:, t].unsqueeze(0)))
        expected = prediction + 0.1 * torch.stack(penalties).mean()
        torch.testing.assert_close(output["loss"], expected)
        for actual, reference in zip(torch.autograd.grad(output["loss"], (z, a)),
                                     torch.autograd.grad(expected, (z, a))):
            torch.testing.assert_close(actual, reference)

    def test_rollout_uses_five_ordered_actions_with_one_frame_of_history(self):
        from third_party.lewm.jepa import JEPA

        model = Mock()
        model.predictor.pos_embedding = torch.zeros(1, 1, 1)
        model.encode.side_effect = lambda info: {"emb": info["pixels"]}
        model.action_encoder = torch.nn.Identity()

        def predict(context, action):
            self.assertEqual(context.shape[1], 1)
            return context + action

        model.predict.side_effect = predict
        actions = torch.arange(10.).reshape(1, 2, 5, 1)
        initial = torch.zeros(1, 2, 1, 1)
        path = JEPA.rollout(model, {"pixels": initial}, actions)["predicted_emb"]
        torch.testing.assert_close(path, torch.cat([initial, actions.cumsum(dim=2)], dim=2))


@unittest.skipUnless(find_spec("stable_pretraining"), "requires the LeWM environment")
class TestPushTProtocol(unittest.TestCase):
    def test_planning_start_selection_preserves_seeded_panels(self):
        import numpy as np
        from third_party.lewm.eval import sample_start_indices

        eligible = np.arange(0, 400, 2)
        released = np.random.default_rng(42).choice(len(eligible) - 1, size=50, replace=False)
        np.testing.assert_array_equal(sample_start_indices(eligible, 50, 42), np.sort(eligible[released]))
        np.testing.assert_array_equal(sample_start_indices(eligible[:50], 50, 42), eligible[:50])
        with self.assertRaisesRegex(ValueError, "only 49"):
            sample_start_indices(eligible[:49], 50, 42)

    def test_training_and_planning_use_the_official_hdf5(self):
        train = config("train", "lewm", training_dataset="pusht")
        plan = config("eval", "pusht")
        self.assertEqual(train.data.dataset.name, "pusht_expert_train.h5")
        self.assertEqual(train.data.dataset.name, plan.eval.dataset_name + ".h5")
        self.assertEqual((train.data.dataset.num_steps, train.model.predictor.num_frames,
                          train.data.dataset.frameskip), (4, 3, 5))
        self.assertEqual((train.trainer.max_epochs, train.loss.sigreg.weight), (10, 0.1))
        self.assertEqual(plan.world.env_name, "swm/PushT-v1")
        self.assertEqual((plan.solver.n_steps, plan.solver.num_samples, plan.solver.topk),
                         (30, 300, 30))
        self.assertEqual((plan.seed, plan.eval.num_eval, plan.eval.goal_offset_steps,
                          plan.eval.eval_budget), (42, 50, 25, 50))


@unittest.skipUnless(find_spec("stable_pretraining"), "requires the LeWM environment")
class TestCubeProtocol(unittest.TestCase):
    def test_cube_training_and_planning_settings(self):
        train = config("train", "lewm", training_dataset="cube")
        plan = config("eval", "cube")
        self.assertEqual(train.data.dataset.name, "ogbench/cube_single_expert.h5")
        self.assertEqual(train.data.dataset.name, plan.eval.dataset_name + ".h5")
        self.assertEqual(list(train.data.dataset.keys_to_load), ["pixels", "action"])
        self.assertEqual((train.trainer.max_epochs, train.data.dataset.num_steps,
                          train.history_size, train.data.dataset.frameskip), (10, 4, 3, 5))
        self.assertEqual((plan.world.env_name, plan.world.env_type), ("swm/OGBCube-v0", "single"))
        self.assertEqual((plan.solver.n_steps, plan.solver.num_samples, plan.solver.topk), (10, 300, 30))
        self.assertEqual((plan.seed, plan.eval.num_eval, plan.eval.goal_offset_steps,
                          plan.eval.eval_budget), (42, 50, 25, 50))
