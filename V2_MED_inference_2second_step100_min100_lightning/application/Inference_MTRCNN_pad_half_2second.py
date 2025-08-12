import sys, os, torch, torchaudio
# import matplotlib.pyplot as plt
sys.path.append(os.path.split(os.path.dirname(os.path.realpath(__file__)))[0])

from framework.models import MTRCNN_pad_half, move_data_to_gpu
from framework.utilities import create_folder
import framework.config as config
import numpy as np

# UnicodeDecodeError: 'charmap' codec can't decode byte 0x8d in position 395: character maps to <undefined>
# (yuanbo_pytorch) E:\Yuanbo\Code\26_MED_MSC\Github\V2_MED_inference_2second_step100_min100>pipreqs --encoding=utf8  ./

def main(argv):

    source_audio_dir = os.path.join(os.getcwd(), 'Input_audio')

    input_audio_name = 'Voz_210208_46.wav'
    audio_path = os.path.join(source_audio_dir, input_audio_name)

    # original_sr = librosa.get_samplerate(audio_path)
    # length = librosa.get_duration(filename=audio_path)
    # print('Now: ', audio_path, ' length: ', length, ' original_sr: ', original_sr)  # (441000,) 44100

    # model
    model_name = 'MTRCNN_pad_half'
    pretrained_model_name = '7_sy_MTRCNN_big_pad_half_0_lr0.001_e100_b64_adamw_final_model.pth'
    n_samples = 20
    # device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # print(f'Evaluating on {device}')

    normalization_mel_file = os.path.join(os.getcwd(), 'Normalization_file',
                                          'MED_add_Aedes_albopictus_norm_mel' + str(config.mel_bins)
                                          + '_win_' + str(config.win_size) \
                                          + '_step_' + str(config.step_size) + '_min_' + str(
                                              config.min_duration) + '.pickle')
    print(normalization_mel_file)

    using_model = eval(model_name)
    model = using_model(class_num=1, dropout=0.2, MC_dropout=True, batchnormal=True, normalization_mel_file=normalization_mel_file)

    model_path = os.path.join(os.getcwd(), 'Pretrained_models', pretrained_model_name)
    pretrained_model = torch.load(model_path, map_location='cpu')
    model.load_state_dict(pretrained_model, strict=False)

    # if torch.cuda.is_available():
    #     model.cuda()

    filename = os.path.basename(__file__).split('.py')[0]
    inference_dir = os.path.join(os.getcwd(), filename, pretrained_model_name.split('.pth')[0])
    create_folder(inference_dir)

    # if length >= int(config.win_size * 0.01):  # 2s
    # audiodata, fs = librosa.core.load(audio_path, sr=config.sample_rate, mono=False)
    waveform = torchaudio.load(audio_path)
    # print(waveform)
    # (tensor([[ 0.0000,  0.0000,  0.0000,  ...,  0.0001,  0.0002, -0.0002],
    #         [ 0.0000,  0.0000,  0.0000,  ...,  0.0001,  0.0002, -0.0002]]), 44100)
    orig_freq = waveform[-1]
    audiodata = torchaudio.functional.resample(waveform[0], orig_freq=orig_freq, new_freq=config.sample_rate)
    # print(audiodata)
    # # (tensor([[ 0.0000,  0.0000,  0.0000,  ...,  0.0001,  0.0002, -0.0002],
    # #         [ 0.0000,  0.0000,  0.0000,  ...,  0.0001,  0.0002, -0.0002]]), 44100)
    # print(audiodata.shape)  # (2, 270838)
    if audiodata.ndim > 1:
        audiodata = torch.mean(audiodata, dim=0)[None]
        # audiodata = audiodata[0][None]
    audiodata = move_data_to_gpu(audiodata, cuda=True)

    y_preds_n_samples = []
    model.eval()
    with torch.no_grad():
        for n_sample in range(n_samples):
            y_pred_sigmoid, mel_feat = model(audiodata)
            all_pred_y = y_pred_sigmoid.data.numpy()

            y_preds_n_samples.append(all_pred_y)

    print('y_preds_n_samples: ', len(y_preds_n_samples))
    # print(np.concatenate(y_preds_n_samples).shape, np.array(y_preds_n_samples).shape)

    final_predictions = np.mean(y_preds_n_samples, axis=0)

    output_file = os.path.join(inference_dir, 'result_' + input_audio_name.replace('.wav', '.txt'))
    np.savetxt(output_file, final_predictions)

    # ######################## optional, plot it ###################################################
    # # print(np.concatenate(all_batch_x).shape)
    # mel_data = mel_feat
    # pred_data = final_predictions.repeat(100)
    #
    # png_file = os.path.join(inference_dir, input_audio_name.replace('.wav', '.png'))
    #
    # plt.cla()
    # plt.close()
    # fig = plt.figure(figsize=(50, 10))
    # axs1 = plt.subplot(2, 1, 1)
    # axs1.set_xlim(xmin=0, xmax=mel_data.shape[0])
    # axs1.set_ylim(ymin=0, ymax=config.mel_bins)
    # axs1.matshow(mel_data.T, origin='lower', aspect='auto', cmap='jet')
    # # axs[0].xlim(0, len(mel_data))
    # # axs[0].ylim(0, config.mel_bins)
    #
    # axs2 = plt.subplot(2, 1, 2)
    # axs2.set_xlim(xmin=0, xmax=len(pred_data))
    # axs2.set_ylim(ymin=0, ymax=1.1)
    # axs2.plot(pred_data)
    # plt.tight_layout()
    #
    # plt.savefig(png_file)
    # # plt.show()
    # plt.close()
    # plt.cla()






if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except (ValueError, IOError) as e:
        sys.exit(e)















