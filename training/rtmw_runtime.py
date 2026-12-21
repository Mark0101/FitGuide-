"""Process-local ORT settings; model assets and pinned rtmlib remain untouched."""
import sys
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose

OPTIONS=dict(intra_op_threads=2,inter_op_threads=1,cudnn_conv_algo_search='HEURISTIC')


def estimator(assets):
    sys.path.insert(0,str(assets/'deps'))
    import torch
    import onnxruntime as ort
    original=ort.InferenceSession
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;options.log_severity_level=3
    def session(*args,**kwargs):
        kwargs['sess_options']=options
        kwargs['providers']=[('CUDAExecutionProvider',dict(cudnn_conv_algo_search='HEURISTIC')),'CPUExecutionProvider']
        return original(*args,**kwargs)
    # Only construction is patched in this isolated, single-run process.
    ort.InferenceSession=session
    try:result=pose.Estimator(assets,'cuda')
    finally:ort.InferenceSession=original
    result.runtime['execution_options']=OPTIONS
    return result
