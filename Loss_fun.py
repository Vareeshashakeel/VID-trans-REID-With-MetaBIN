from loss.center_loss import CenterLoss
from loss.softmax_loss import CrossEntropyLabelSmooth
from loss.triplet_loss import TripletLoss
import torch.nn.functional as F


def make_loss(num_classes, use_local_center=False):
    """Research-clean loss for MetaBIN ablation.

    Default behaviour keeps center loss only on the global feature so MetaBIN is
    the only meaningful change relative to the no-camera baseline.
    """
    center_global = CenterLoss(num_classes=num_classes, feat_dim=768, use_gpu=True)
    center_local = CenterLoss(num_classes=num_classes, feat_dim=3072, use_gpu=True) if use_local_center else None

    triplet = TripletLoss()
    xent = CrossEntropyLabelSmooth(num_classes=num_classes)

    def loss_func(score, feat, target):
        if isinstance(score, list):
            id_loss_local = [xent(scor, target) for scor in score[1:]]
            id_loss_local = sum(id_loss_local) / len(id_loss_local)
            id_loss = 0.25 * id_loss_local + 0.75 * xent(score[0], target)
        else:
            id_loss = xent(score, target)

        if isinstance(feat, list):
            tri_loss_local = [triplet(F.normalize(feats, p=2, dim=1), target)[0] for feats in feat[1:]]
            tri_loss_local = sum(tri_loss_local) / len(tri_loss_local)
            tri_loss = 0.25 * tri_loss_local + 0.75 * triplet(F.normalize(feat[0], p=2, dim=1), target)[0]

            center_loss = center_global(feat[0], target)
            if use_local_center and center_local is not None:
                aux = [center_local(feats, target) for feats in feat[1:]]
                aux = sum(aux) / len(aux)
                center_loss = 0.75 * center_loss + 0.25 * aux
        else:
            tri_loss = triplet(F.normalize(feat, p=2, dim=1), target)[0]
            center_loss = center_global(feat, target)

        return id_loss + tri_loss, center_loss

    return loss_func, center_global, center_local
