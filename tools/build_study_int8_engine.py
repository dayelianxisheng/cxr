"""Build a TensorRT mixed INT8/FP16 study engine using training-only calibration."""
import argparse,hashlib,json,datetime
from pathlib import Path
import numpy as np
import torch
import tensorrt as trt
import onnx
from onnx import numpy_helper

class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self,data,cache):
        super().__init__();loaded=np.load(data);self.data={k:loaded[k] for k in loaded.files};loaded.close();self.cache=cache;self.index=0
        self.x=torch.empty((2,3,448,448),dtype=torch.float32,device='cuda')
        self.v=torch.empty((2,),dtype=torch.int64,device='cuda')
    def get_batch_size(self):return 1
    def get_batch(self,names):
        if self.index+2>len(self.data['images']):return None
        a=self.data['images'][self.index:self.index+2].astype(np.float32)/255
        a=np.repeat(a[:,None],3,1)
        a=(a-np.array([.485,.456,.406],np.float32)[None,:,None,None])/np.array([.229,.224,.225],np.float32)[None,:,None,None]
        self.x.copy_(torch.from_numpy(a));self.v.copy_(torch.from_numpy(self.data['views'][self.index:self.index+2]).long());torch.cuda.synchronize();self.index+=2
        if self.index%32==0:print('CALIBRATION',self.index,flush=True)
        return [int({'images':self.x,'view_ids':self.v}[n].data_ptr()) for n in names]
    def read_calibration_cache(self):return self.cache.read_bytes() if self.cache.exists() else None
    def write_calibration_cache(self,cache):self.cache.write_bytes(cache)

def main():
    p=argparse.ArgumentParser();p.add_argument('--onnx',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);a=p.parse_args()
    print('START',datetime.datetime.now(),str(a.onnx),flush=True)
    logger=trt.Logger(trt.Logger.WARNING);b=trt.Builder(logger);n=b.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH));parser=trt.OnnxParser(n,logger)
    graph=onnx.load(str(a.onnx))
    # Implicit PTQ expects floating-point weight tensors. Normalize the FP16
    # export to FP32 before calibration so large GEMMs can actually quantize.
    for tensor in graph.graph.initializer:
        if tensor.data_type==onnx.TensorProto.FLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32),tensor.name))
    for value in list(graph.graph.input)+list(graph.graph.output)+list(graph.graph.value_info):
        if value.type.tensor_type.elem_type==onnx.TensorProto.FLOAT16:value.type.tensor_type.elem_type=onnx.TensorProto.FLOAT
    for node in graph.graph.node:
        for attr in node.attribute:
            if attr.type==onnx.AttributeProto.TENSOR and attr.t.data_type==onnx.TensorProto.FLOAT16:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float32),attr.t.name))
            if node.op_type=='Cast' and attr.name=='to' and attr.i==onnx.TensorProto.FLOAT16:attr.i=onnx.TensorProto.FLOAT
    onnx.checker.check_model(graph)
    if not parser.parse(graph.SerializeToString()):raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    for i in range(n.num_inputs):
        if n.get_input(i).name=='images':n.get_input(i).dtype=trt.float32
    c=b.create_builder_config();c.set_flag(trt.BuilderFlag.FP16);c.set_flag(trt.BuilderFlag.INT8);c.builder_optimization_level=2;c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,4<<30)
    profile=b.create_optimization_profile();profile.set_shape('images',(1,3,448,448),(2,3,448,448),(4,3,448,448));profile.set_shape('view_ids',(1,),(2,),(4,));c.add_optimization_profile(profile);c.set_calibration_profile(profile)
    c.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    forced=0
    for i in range(n.num_layers):
        layer=n.get_layer(i)
        if 'backbone' in layer.name and layer.type in (trt.LayerType.MATRIX_MULTIPLY,trt.LayerType.CONVOLUTION):
            layer.precision=trt.int8;forced+=1
    print('INT8_BACKBONE_LAYERS',forced,flush=True)
    assert forced>50
    calib=Calibrator(a.calibration,a.output.with_suffix('.calibration'));c.int8_calibrator=calib
    blob=b.build_serialized_network(n,c)
    if blob is None:raise RuntimeError('engine build failed')
    a.output.write_bytes(blob)
    report=dict(onnx_sha256=hashlib.sha256(a.onnx.read_bytes()).hexdigest(),engine_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),engine_bytes=a.output.stat().st_size,calibration_sha256=hashlib.sha256(a.calibration.read_bytes()).hexdigest(),precision='TensorRT INT8 with FP16 fallback, FP32 input',tensorrt=trt.__version__,finished=str(datetime.datetime.now()))
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print('COMPLETE',report,flush=True)
if __name__=='__main__':main()
