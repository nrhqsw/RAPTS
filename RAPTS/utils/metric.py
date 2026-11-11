import numpy as np

class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.eps = 1e-10
        self.confusion_matrix = np.zeros((self.num_class, self.num_class), dtype=np.float64)

    def Pixel_Accuracy(self):
        # acc = (TP + TN) / (TP + TN + FP + FN)
        total = self.confusion_matrix.sum()
        if total == 0:
            return 0.0
        acc = np.diag(self.confusion_matrix).sum() / (total + self.eps)
        return acc

    def Pixel_Accuracy_Class(self):
        # 每一类的准确率，再取平均
        # acc = TP / (TP + FN)
        acc = np.diag(self.confusion_matrix) / (
            self.confusion_matrix.sum(axis=1) + self.eps
        )
        acc_class = np.nanmean(acc)
        return acc_class

    def F1_Score(self):
        precision = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=0) + self.eps
        )
        recall = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1) + self.eps
        )
        f1 = 2 * precision * recall / (precision + recall + self.eps)
        return f1

    def Precision_Recall(self):
        precision = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=0) + self.eps
        )
        recall = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1) + self.eps
        )
        return precision, recall

    def Mean_F1_Score(self):
        """
        注意：
        如果你的数据集有 ignore_index（比如 LoveDA 常见 ignore_index=0），
        不建议直接用这个函数的结果作为最终 mF1。
        更稳妥的做法是在 evaluate.py 里：
            val_F1 = metric.F1_Score()
            val_mF1 = np.nanmean(np.delete(val_F1, ignore_index, axis=0))
        """
        f1 = self.F1_Score()
        mean_f1 = np.nanmean(f1)
        return mean_f1

    def Intersection_over_Union(self):
        iou = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1)
            + np.sum(self.confusion_matrix, axis=0)
            - np.diag(self.confusion_matrix)
            + self.eps
        )
        return iou

    def Mean_Intersection_over_Union(self):
        """
        注意：
        如果你的数据集有 ignore_index（比如 LoveDA 常见 ignore_index=0），
        不建议直接用这个函数的结果作为最终 mIoU。
        更稳妥的做法是在 evaluate.py 里：
            val_IoU = metric.Intersection_over_Union()
            val_mIoU = np.nanmean(np.delete(val_IoU, ignore_index, axis=0))
        """
        iou = self.Intersection_over_Union()
        miou = np.nanmean(iou)
        return miou

    def Frequency_Weighted_Intersection_over_Union(self):
        # FWIoU = sum_i (freq_i * IoU_i)
        total = np.sum(self.confusion_matrix)
        if total == 0:
            return 0.0

        freq = np.sum(self.confusion_matrix, axis=1) / (total + self.eps)
        iu = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1)
            + np.sum(self.confusion_matrix, axis=0)
            - np.diag(self.confusion_matrix)
            + self.eps
        )

        fw_iou = (freq[freq > 0] * iu[freq > 0]).sum()
        return fw_iou

    def Kappa(self):
        total = self.confusion_matrix.sum()
        if total == 0:
            return 0.0

        # 观察一致性
        po = np.diag(self.confusion_matrix).sum() / (total + self.eps)

        # 预测边缘分布、真实边缘分布
        sum_pred = np.sum(self.confusion_matrix, axis=0)
        sum_true = np.sum(self.confusion_matrix, axis=1)

        # 随机一致性
        pe = np.sum(sum_pred * sum_true) / ((total ** 2) + self.eps)

        # Kappa
        kappa = (po - pe) / (1 - pe + self.eps)
        return kappa

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype(int) + pre_image[mask].astype(int)
        count = np.bincount(label, minlength=self.num_class ** 2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class, self.num_class), dtype=np.float64)

def measure_pa_miou(num_class, gt_image, pre_image):
    metric = Evaluator(num_class)
    metric.add_batch(gt_image, pre_image)
    acc = metric.Pixel_Accuracy()
    mIoU = metric.Mean_Intersection_over_Union()
    print("Pixel_Accuracy:", acc, "mean_IOU:", mIoU)