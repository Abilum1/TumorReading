param([string]$Mode='ct')
$r='E:/017graduate/TumorReading'
$dst="$r/stage1_v15_retest"
$old="$r/lung_model_benchmark"
$mounts=@('--mount',"type=bind,source=$((Resolve-Path work).Path),target=/bench,readonly",'--mount',"type=bind,source=$r/肺肿瘤模型权重,target=/weights,readonly",'--mount',"type=bind,source=$dst,target=/data",'--mount',"type=bind,source=$old,target=/previous,readonly",'--mount',"type=bind,source=$old/nnunetv1,target=/data/nnunetv1,readonly")
docker run --rm --name "stage1-v15-$Mode" --gpus all @mounts -e BENCHMARK_DATA=/data -e BENCHMARK_WEIGHTS=/weights -e PYTHONPATH=/data/stage1_pydeps:/previous/linux_packages:/previous/medpy_source --entrypoint python tumor-grpc-runtime:2.10.0-cu128 -u "/bench/run_bamf_${Mode}_native.py" *> "$dst/${Mode}_inference.log"
exit $LASTEXITCODE

