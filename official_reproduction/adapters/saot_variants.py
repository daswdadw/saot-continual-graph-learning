"""Explicit embedding-distillation alternatives; never relabel another method."""
import torch.nn.functional as F


def distillation_term(mode, students, teachers):
    if mode == 'no_distill':
        return students[0].sum() * 0
    if mode not in ('cosine', 'mse'):
        raise ValueError(f'Unsupported embedding distillation variant: {mode}')
    terms = []
    for student, teacher in zip(students, teachers):
        teacher = teacher.detach()
        if mode == 'cosine':
            terms.append((1 - F.cosine_similarity(student, teacher, dim=1)).mean())
        else:
            terms.append(F.mse_loss(student, teacher))
    return sum(terms) / len(terms)
