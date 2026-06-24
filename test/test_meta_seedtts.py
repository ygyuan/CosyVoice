import sys
import argparse
import traceback
import os
import numpy as np
from scipy.io.wavfile import write
import torch

import time
import pdb

sys.path.append('third_party/Matcha-TTS')
from cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2
from cosyvoice.utils.file_utils import load_wav
import torchaudio

import contextlib
import wave
def get_duration_wav(file_path):
    """
    :param file_path:
    :return:
    """
    with contextlib.closing(wave.open(file_path, 'r')) as f:
        frames = f.getnframes()
        rate = f.getframerate()
        duration = frames / float(rate)
    return duration

#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("metalst", type=str, help="the archive filename")
    parser.add_argument("infer_dir", type=str, help="the archive filename") 
    if len(sys.argv) != 3:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#

def main():
    args = check_argv()
    metalst = args.metalst
    infer_dir = args.infer_dir
    os.makedirs(infer_dir, exist_ok=True)

    #cosyvoice = CosyVoice2('pretrained_models/CosyVoice2-0.5B', load_jit=False, load_trt=False, fp16=False)
    cosyvoice = CosyVoice('pretrained_models/CosyVoice-300M-25Hz', load_jit=False, load_trt=False, fp16=False)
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

        if not os.path.isabs(prompt_wav):
            prompt_wav = os.path.join(os.path.dirname(metalst), prompt_wav)

        if infer_wav == "":
            infer_wav = os.path.join(infer_dir, utt+".wav")

        #if not os.path.isabs(infer_wav):
        #    infer_wav = os.path.join(os.path.dirname(metalst), infer_wav)

        print(prompt_wav, prompt_text, infer_wav, infer_text)


        if not os.path.exists(infer_wav):
            T1 = time.time()
            
            sample_rate = 24000
            audio = []
            prompt_speech_16k = load_wav(prompt_wav, 16000)
            for j in cosyvoice.inference_zero_shot(infer_text, prompt_text, prompt_speech_16k, stream=False):
                # torchaudio.save(infer_wav, j['tts_speech'], cosyvoice.sample_rate)
                audio.append(j['tts_speech'][0].numpy())
                sample_rate = cosyvoice.sample_rate

            audio = np.hstack(audio)
            T2 = time.time()

            # pdb.set_trace()
            write(infer_wav, sample_rate, (audio*32768).astype(np.int16))
            T3 = time.time()

            dur_prompt = get_duration_wav(prompt_wav)
            dur_infer = get_duration_wav(infer_wav)
            time_cost.append([T2-T1, T3-T2, dur_prompt, dur_infer])
    time_cost = np.array(time_cost)
    print("average time_cost:", np.mean(time_cost, axis=0))

if __name__ == '__main__':
    main()  
