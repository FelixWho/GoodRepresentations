import unittest
import numpy as np
import torch
from torch import nn
import static_encoder as core
from better_teacher import (DenoisingTeacher, observe, inverse_observation, teacher_data,
                            teacher_loss, verify_teacher, require_verified_teachers)


class MeasurementDenoiser(nn.Module):
    def forward(self,x):
        return x[:,:12]

    def denoise(self,x):
        return x[:,:12]


class CollapsedDenoiser(nn.Module):
    def forward(self,x):
        return torch.zeros_like(x[:,:12])

    def denoise(self,x):
        return torch.zeros_like(x[:,:12])


class BetterTeacherChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_observation_inverse_recovers_factors_without_training_labels(self):
        for kind in ("linear","nonlinear"):
            _,meta=core.make_dataset(kind,0,512,256)
            s=np.random.default_rng(1).uniform(-1,1,(128,3))
            np.testing.assert_allclose(inverse_observation(observe(s,meta,kind),meta),s,atol=1e-13)

    def test_pretraining_has_separate_full_range_support(self):
        data,meta=core.make_dataset("nonlinear",0,512,256)
        extra=teacher_data("nonlinear",0,meta,1024)
        student=data["train"]["factors"]
        broad=extra["pretrain"]["factors"]
        self.assertFalse(np.any((student[:,0]>0)&(student[:,1]>0)))
        self.assertTrue(np.any((broad[:,0]>0)&(broad[:,1]>0)))
        self.assertFalse(np.array_equal(student,broad[:len(student)]))

    def test_gate_accepts_information_preservation_rejects_collapse(self):
        _,meta=core.make_dataset("nonlinear",0,512,256)
        data=teacher_data("nonlinear",0,meta,1024)
        good=verify_teacher(MeasurementDenoiser(),data,meta,np.zeros(12),np.eye(12))
        bad=verify_teacher(CollapsedDenoiser(),data,meta,np.zeros(12),np.eye(12))
        self.assertTrue(good["passed"])
        self.assertFalse(bad["passed"])
        self.assertEqual(good["validation"]["balanced_nuisance_only_mse"],0.)

    def test_student_gate_cannot_drop_failed_seed(self):
        good={"verification":{"passed":True}}
        bad={"verification":{"passed":False}}
        require_verified_teachers({"a":good,"b":good},2)
        with self.assertRaises(RuntimeError):
            require_verified_teachers({"a":good,"b":bad},2)
        with self.assertRaises(RuntimeError):
            require_verified_teachers({"a":good},2)

    def test_denoising_gradients_reach_encoder_and_reconstructor(self):
        torch.manual_seed(1)
        model=DenoisingTeacher()
        a,b,ref=torch.randn(64,14),torch.randn(64,14),torch.randn(256,14)
        clean=torch.randn(64,12)
        loss,parts=teacher_loss(model,a,b,clean,ref)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()),0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()),0)
        self.assertFalse(any("factor" in name for name,_ in model.named_parameters()))


if __name__=="__main__":
    unittest.main()
