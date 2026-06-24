current_dir=$(pwd)
cd $current_dir
set -exo
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$current_dir:$current_dir/GPT_SoVITS

stage=3
stop_stage=3

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"

    for lang in en; do
        for exp_name in cosyvoice_25kh; do
            export CUDA_VISIBLE_DEVICES=0
            results_dir=results/${lang} && mkdir -p ${results_dir}  
            #[ ! -d ${results_dir}/${exp_name} ] && \
                python3 test/test_meta_seedtts.py ${results_dir}/meta_${exp_name}.lst ${results_dir}/${exp_name}
            # exit 0

            #[ ! -f ${results_dir}/results_${exp_name}_wer.txt ] && \
                python3 scripts/local/test_wer.py ${results_dir}/meta_${exp_name}.lst ${results_dir}/results_${exp_name}_wer.txt --lang ${lang} --infer_dir ${exp_name}
            #[ ! -f ${results_dir}/results_${exp_name}_secs.txt ] && \
                python3 scripts/local/test_secs.py ${results_dir}/meta_${exp_name}.lst ${results_dir}/results_${exp_name}_secs.txt --infer_dir ${exp_name}
            #[ ! -f ${results_dir}/results_${exp_name}_secs.txt ] && \
                python3 scripts/local/test_sim.py ${results_dir}/meta_${exp_name}.lst ${results_dir}/results_${exp_name}_sim.txt --infer_dir ${exp_name}

            wav_list=list_${lang}_${exp_name}.txt
            output_dir=$results_dir/${exp_name}/
            #[ ! -f $wav_list ] && \
            #    find $output_dir -name "*.wav" | sort -k 1 | awk '{print "file "$1}' | grep -v "normalized_output" > $wav_list
            #[ ! -f ${results_dir}/results_${exp_name}_dnsmos.txt ] && \
            #    python3 scripts/local/test_dnsmos.py $wav_list ${results_dir}/results_${exp_name}_dnsmos.txt

            #wav_path=output_${lang}_${exp_name}.wav
            # [ ! -f ${wav_path} ] && \
            #    ffmpeg -f concat -safe 0 -i $wav_list -af "volume=0dB" -c:a pcm_s16le normalized_output.wav
        done
    done
fi
echo "success on `date`"
exit 0
