# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import print_function

import argparse
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
import os
import torch
import torchaudio
from hyperpyyaml import load_hyperpyyaml
from tqdm import tqdm
from cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2
from cosyvoice.utils.file_utils import load_wav
import pdb
from time import time
import numpy as np


def get_duration_wav(audio_path):
    audio, sample_rate = torchaudio.load(audio_path)
    num_channels = audio.shape[0]
    return audio.shape[1] / (sample_rate * num_channels)


def get_args():
    parser = argparse.ArgumentParser(description='inference with your model')
    parser.add_argument('--config', required=True, help='config file')
    parser.add_argument('--gpu',
                        type=int,
                        default=-1,
                        help='gpu id for this rank, -1 for cpu')
    parser.add_argument('--num_workers',
                        type=int,
                        default=0,
                        help='number of workers for this rank, 0 for no num_workers')
    parser.add_argument('--metalst', required=True, help='asr result file')
    parser.add_argument('--model_dir', required=True, help='asr result file')
    parser.add_argument('--result_dir', required=True, help='asr result file')
    args = parser.parse_args()
    print(args)
    return args


def main():
    args = get_args()
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(levelname)s %(message)s')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    # Init cosyvoice models from configs
    use_cuda = args.gpu >= 0 and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    with open(args.config, 'r') as f:
        configs = load_hyperpyyaml(f)

    model_dir = args.model_dir
    metalst = args.metalst 
    infer_dir = args.result_dir

    # cosyvoice = CosyVoice(model_dir, load_jit=False, fp16=True)
    cosyvoice = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=True)


    os.makedirs(args.result_dir, exist_ok=True)
    with torch.no_grad():
        time_cost = []
        for index, line in enumerate(open(metalst, mode="r", encoding="utf-8")):
            line = line.split("\n")[0].split("|")
            prompt_text = ""
            infer_wav = ""
            if len(line) == 5:
                utt, prompt_text, prompt_wav, infer_text, infer_wav = line
            elif len(line) == 4:
                utt, prompt_text, prompt_wav, infer_text = line
            elif len(line) == 3:
                utt, infer_text, prompt_wav = line
            else:
                print("invalid format")

            #if not os.path.isabs(prompt_wav):
            #    prompt_wav = os.path.join(os.path.dirname(metalst), prompt_wav)

            if infer_wav == "":
                infer_wav = os.path.join(infer_dir, utt+".wav")

            #if not os.path.isabs(infer_wav):
            #    infer_wav = os.path.join(os.path.dirname(metalst), infer_wav)
            print(prompt_wav, prompt_text, infer_wav, infer_text)

            #dur_prompt = get_duration_wav(prompt_wav)
            #dur_infer = get_duration_wav(infer_wav)
            #print(dur_prompt, dur_infer)
            # quit()
            prompt_speech_16k = load_wav(prompt_wav, 16000)
            T1 = time()
            for i, j in enumerate(cosyvoice.inference_zero_shot(infer_text, prompt_text, prompt_speech_16k, stream=False)):
                tts_speeches = j['tts_speech']
                torchaudio.save(infer_wav, tts_speeches, sample_rate=22050)
                print(prompt_wav, infer_wav)
                # run_time = []
                run_time = [time() - T1]
                run_time.append(get_duration_wav(prompt_wav))
                run_time.append(get_duration_wav(infer_wav))
                time_cost.append(run_time)
                
        time_cost = np.array(time_cost)
        print("average time_cost:", np.mean(time_cost, axis=0))
                 

if __name__ == '__main__':
    main()
