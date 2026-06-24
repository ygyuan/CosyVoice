set -exo
current_dir=$(pwd)
cd ${current_dir}
export PYTHONPATH=/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice:$PYTHONPATH
export TOKENIZERS_PARALLELISM=False

stage=2
stop_stage=2


if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"
    for exp_name in test_demo4; do
        config=./pretrained_models/CosyVoice2-0.5B/cosyvoice.yaml
        metalst=./datasets/meta_${exp_name}.lst
        model_dir=./pretrained_models/CosyVoice2-0.5B
        result_dir=./results/${exp_name}_CosyVoice2
        python3 cosyvoice/bin/inference_test_demo.py \
            --gpu 0 --num_worker 0 \
            --config ${config} \
            --metalst ${metalst} \
            --model_dir ${model_dir} \
            --result_dir ${result_dir}
    done
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"
    lang=zh
    for t in test_demo4; do
        for exp_name in ${t}_CosyVoice2; do
            results_dir=results
            [ ! -f ${results_dir}/results_${exp_name}_wer.txt ] && \
                python3 scripts/local/test_wer.py ${results_dir}/meta_${t}.lst ${results_dir}/results_${exp_name}_wer.txt --lang ${lang} --infer_dir ${exp_name}
            [ ! -f ${results_dir}/results_${exp_name}_secs.txt ] && \
                python3 scripts/local/test_secs.py ${results_dir}/meta_${t}.lst ${results_dir}/results_${exp_name}_secs.txt --infer_dir ${exp_name}

            wav_list=list_${t}.txt
            output_dir=$results_dir/${exp_name}/
            #[ ! -f $wav_list ] && \
                find $output_dir -name "*.wav" | sort -k 1 | awk '{print "file "$1}' | grep -v "normalized_output" > $wav_list
            [ ! -f ${results_dir}/results_${exp_name}_dnsmos.txt ] && \
                python3 scripts/local/test_dnsmos.py $wav_list ${results_dir}/results_${exp_name}_dnsmos.txt

            wav_path=$results_dir/merged_${exp_name}.wav
            [ ! -f ${wav_path} ] && \
                ffmpeg -f concat -safe 0 -i $wav_list -af "volume=0dB" -c:a pcm_s16le $wav_path
        done
    done
fi

echo "success on `date`"
exit 0
