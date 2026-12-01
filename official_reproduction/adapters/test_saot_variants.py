"""AutoDL regression tests for separately labelled SAOT objective adapters."""
import unittest
import torch
from saot_variants import distillation_term


class VariantTests(unittest.TestCase):
    def test_teacher_is_detached_and_student_receives_gradient(self):
        for mode in ('cosine', 'mse'):
            teacher = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
            student = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
            loss = distillation_term(mode, (student, student), (teacher, teacher))
            loss.backward()
            self.assertIsNone(teacher.grad)
            self.assertTrue(torch.isfinite(student.grad).all())
            self.assertGreater(float(student.grad.abs().sum()), 0)

    def test_no_distillation_is_zero(self):
        student = torch.randn(4, 3, requires_grad=True)
        loss = distillation_term('no_distill', (student, student), None)
        self.assertEqual(float(loss), 0.)

    def test_unknown_variant_rejected(self):
        with self.assertRaises(ValueError):
            distillation_term('renamed_method', None, None)


if __name__ == '__main__':
    unittest.main()
