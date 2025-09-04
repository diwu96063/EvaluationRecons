import warnings
import numpy as np
import open3d as o3d

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # threshold
    threshold = 0.05

    # create a random point cloud as ground truth
    gt = o3d.geometry.PointCloud()
    gt.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))

    # add a shift the point cloud as reconstruction
    recon = o3d.geometry.PointCloud()
    recon.points = o3d.utility.Vector3dVector(np.asarray(gt.points) + 0.05)

    # compute_point_cloud_distance(source, target)
    # accuracy
    dist_recon_to_gt = o3d.geometry.PointCloud.compute_point_cloud_distance(recon, gt)
    # completeness
    dist_gt_to_recon = o3d.geometry.PointCloud.compute_point_cloud_distance(gt,recon)

    if len(dist_recon_to_gt) and len(dist_gt_to_recon):
        precision = float(sum(d< threshold for d in dist_recon_to_gt)) /float(len(dist_recon_to_gt))
        recall = float(sum(d< threshold for d in dist_gt_to_recon)) /float(len(dist_gt_to_recon))
        fscore = 2*recall*precision/(recall+precision)

        chamfer_dist = np.mean(dist_recon_to_gt) + np.mean(dist_gt_to_recon)

        print(f"accuracy:{precision*100:.2f}%")
        print(f"recall:{recall*100:.2f}%")
        print(f"fscore:{fscore*100:.2f}%")

        print(f"chamfer distance:{chamfer_dist:.4f}")

