"""Run the published MONAI RetinaNet checkpoint with bounded GPU tiles."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet,resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets.resnet import resnet50

def main():
    p=argparse.ArgumentParser()
    for k in ('root','weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone=resnet50(spatial_dims=3,n_input_channels=1,conv1_t_stride=[2,2,1],conv1_t_size=[7,7,7])
    extractor=resnet_fpn_feature_extractor(backbone,3,False,[1,2],None)
    net=RetinaNet(3,1,3,extractor,[16,16,8],use_list_output=False).to(device)
    net.load_state_dict(torch.load(a.weights, map_location='cpu',weights_only=True))
    anchor=AnchorGeneratorWithAnchorShape(feature_map_scales=[1,2,4],base_anchor_shapes=[[6,8,4],[8,6,5],[10,10,6]])
    det=RetinaNetDetector(network=net,anchor_generator=anchor,spatial_dims=3,num_classes=1,size_divisible=[16,16,8])
    det.set_target_keys(box_key='box',label_key='label')
    det.set_box_selector_parameters(score_thresh=.008,topk_candidates_per_level=1000,nms_thresh=.22,detections_per_img=500)
    det.set_sliding_window_inferer(roi_size=[192,192,72],overlap=.30,sw_batch_size=1,mode='constant',sw_device=device,device='cpu')
    det.eval()
    for f in sorted((a.root/'images').glob('*/ct_lung_input.nii.gz')):
        case=f.parent.name
        if a.case and case!=a.case:continue
        output=a.out/f'{case}.json'
        if output.exists():continue
        print(case,'started',flush=True)
        src=sitk.DICOMOrient(sitk.ReadImage(str(f)),'RAS')
        spacing=[.703125,.703125,1.25]
        size=[int(round((n-1)*h/k))+1 for n,h,k in zip(src.GetSize(),src.GetSpacing(),spacing)]
        image=sitk.Resample(src,size,sitk.Transform(),sitk.sitkLinear,src.GetOrigin(),spacing,src.GetDirection(),-1024,sitk.sitkFloat32)
        input=torch.from_numpy((np.clip(sitk.GetArrayFromImage(image).transpose(2,1,0),-1024,300)+1024)/1324).unsqueeze(0).contiguous()
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            pred=det([input],use_inferer=True)[0]
        rows=[]
        for box,score in zip(pred['box'].cpu().numpy(),pred['label_scores'].cpu().numpy()):
            p0=image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in box[:3]))
            p1=image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in box[3:]))
            rows.append(dict(low=list(np.minimum(p0,p1)),high=list(np.maximum(p0,p1)),score=float(score)))
        output.write_text(json.dumps(rows))
        print(case,len(rows),flush=True)
if __name__=='__main__':main()
