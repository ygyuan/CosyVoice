from cosyvoice.cli.cosyvoice import CosyVoice
from cosyvoice.utils.file_utils import load_wav
import torchaudio

cosyvoice = CosyVoice('pretrained_models/CosyVoice-300M-25Hz')
# vc usage
#prompt_speech_16k = load_wav('zero_shot_prompt.wav', 16000)
#source_speech_16k = load_wav('cross_lingual_prompt.wav', 16000)

source_speech_16k = load_wav('ft_local/ori.wav', 16000)
prompt_speech_list = ['ft_local/ref_1.wav', 'ft_local/ref_2.wav', 'ft_local/ref_3.wav', 'ft_local/ref_4.wav', 'ft_local/ref_5.wav']
for i, path in enumerate(prompt_speech_list):
    prompt_speech_16k = load_wav(path, 16000)
    for j in cosyvoice.inference_vc(source_speech_16k, prompt_speech_16k, stream=False):
        torchaudio.save('ft_local/{}.wav'.format(i+1), j['tts_speech'], 22050)

