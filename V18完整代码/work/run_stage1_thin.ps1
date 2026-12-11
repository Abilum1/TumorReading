param([ValidateSet('BAMF','CLN')][string]$Branch='BAMF')
$r='E:/017graduate/TumorReading'
$d="$r/stage1_thin_retest"
$o="$r/lung_model_benchmark"
$w=(Resolve-Path work).Path
$s=if($Branch -eq 'BAMF'){'stage1_thin_inference.py'}else{'run_nnunet.py'}
$tail=if($Branch -eq 'CLN'){@('CLN')}else{@()}
if($Branch -eq 'CLN'){
    while(docker ps --filter name=stage1-thin-CLN-early --format '{{.Names}}'){Start-Sleep -Seconds 8}
    if((Get-ChildItem "$d/predictions/CLN" -Filter '*.nii.gz' -File -ErrorAction SilentlyContinue|Measure-Object).Count -eq 12){exit 0}
}
docker run --rm --name "stage1-thin-$Branch" --gpus all --mount "type=bind,source=$w,target=/bench,readonly" --mount "type=bind,source=$r/肺肿瘤模型权重,target=/weights,readonly" --mount "type=bind,source=$d,target=/data" --mount "type=bind,source=$o,target=/previous,readonly" --mount "type=bind,source=$o/nnunetv1,target=/data/nnunetv1,readonly" -e BENCHMARK_DATA=/data -e BENCHMARK_WEIGHTS=/weights -e BENCHMARK_WAIT=1 -e PYTHONPATH=/previous/linux_packages:/previous/medpy_source --entrypoint python tumor-grpc-runtime:2.10.0-cu128 -u "/bench/$s" @tail *> "$d/${Branch}_inference.log"
exit $LASTEXITCODE

