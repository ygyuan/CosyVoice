set -exo
current_dir=$(pwd)
cd ${current_dir}
export PYTHONPATH=/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice:$PYTHONPATH

stage=2
stop_stage=2

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"
    input_wav="/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/seed-vc/examples/source/yae_0.wav"
    ref_wav="/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/seed-vc/examples/reference/dingzhen_0.wav"
    output_wav="test/vc_yae_0_dingzhen_0_v5.wav"    # [ ! -f $output_wav ] && \
        CUDA_VISIBLE_DEVICES="0" python3 test/voice_conversion.py ${input_wav} ${ref_wav} ${output_wav} --model_type pytorch    python3 scripts/local/test_secs_bywav.py ${ref_wav} ${output_wav}

fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"

    for exp_name in cosyvoice_vc_spk seed_vc_spk; do
        results_dir=ft_local
        [ ! -f ${results_dir}/results_${exp_name}_secs.txt ] && \
            python3 scripts/local/test_secs.py ${results_dir}/meta_spk.lst ${results_dir}/results_${exp_name}_secs.txt --infer_dir ${exp_name}
    done
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"

    #for exp_name in cosyvoice_vc facodec_vc gptsovits_vc seed_vc; do
    for exp_name in seed_whisper_small2_vc; do
        results_dir=ft_local
        [ ! -f ${results_dir}/results_${exp_name}_secs.txt ] && \
            python3 scripts/local/test_secs.py ${results_dir}/meta.lst ${results_dir}/results_${exp_name}_secs.txt --infer_dir ${exp_name}
    done
fi
echo "success on `date`"
exit 0
