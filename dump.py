import json, struct
from c5 import *
ex=json.load(open('extras.json'))
def png(path):
    with open(path,'rb') as f: d=f.read(24)
    return struct.unpack('>II',d[16:24])
blocks=[]
for b in B:
    b=list(b)
    if b[0]=='p' or b[0]=='eq': b[1]=b[1].replace('{EMB}',f"{ex['timing_embed_ms']:.1f}").replace('{EXT}',f"{ex['timing_extract_ms']:.1f}")
    if b[0]=='fig':
        fn=dict(block='fig_block',delta='fig_deltamap',wave='fig_wave',pesq='fig_pesq',ber='fig_ber_attacks',trade='fig_tradeoff',cap='fig_capacity',sa='fig_steganalysis')[b[1]]+'.png'; w,h=png('figs/'+fn); b+= [w,h,fn]
    blocks.append(b)
refs=[
"A. A. Pekerti, A. Sasongko, and A. Indrayanto, “Secure end-to-end voice communication: A comprehensive review of steganography, modem-based cryptography, and chaotic cryptography techniques,” IEEE Access, vol. 12, pp. 75146–75168, 2024.",
"C. J. Santin-Cruz and G. Jovanovic Dolecek [initials as recorded], “Audio watermarking: Review, analysis, and classification of the most recent conventional cutting-edge results,” Appl. Sci., vol. 15, no. 21, Art. no. 11514, 2025, doi: 10.3390/app152111514.",
"H. T. Elshoush and M. M. Mahmoud, “Ameliorating LSB using piecewise linear chaotic map and one-time pad for superlative capacity, imperceptibility and secure audio steganography,” IEEE Access, vol. 11, pp. 33354–33380, 2023, doi: 10.1109/ACCESS.2023.3259902.",
"Chen, Wang, Yan, and Wang [given names not captured], “Learning to generate steganographic cover for audio steganography using GAN,” IEEE Access, vol. 9, pp. 88098–88107, 2021, doi: 10.1109/ACCESS.2021.3090445.",
"O. Veselska, O. Lavrynenko, R. Odarchenko, M. Zaliskyi, D. Bakhtiiarov, M. Karpinski, and S. Rajba, “A wavelet-based steganographic method for text hiding in an audio signal,” Sensors, vol. 22, no. 15, Art. no. 5832, 2022, doi: 10.3390/s22155832.",
"Zhao, Chen, and Tu [given names not captured], “Wavelet-domain information-hiding technology with high-quality audio signals on MEMS sensors,” Sensors, vol. 22, no. 17, Art. no. 6548, 2022, doi: 10.3390/s22176548.",
"Peng, Liao, and Tang [given names not captured], “Audio steganalysis using multi-scale feature fusion-based attention neural network,” IET Commun., 2024, doi: 10.1049/cmu2.12806.",
"W. M. Eid, S. S. Alotaibi, H. M. Alqahtani, and S. Q. Saleh, “Digital image steganalysis: Current methodologies and future challenges,” IEEE Access, vol. 10, pp. 92321–92336, 2022, doi: 10.1109/ACCESS.2022.3202905.",
"Z. Wu, J. Guo, C. Zhang, and C. Li, “Steganography and steganalysis in voice over IP: A review,” Sensors, vol. 21, no. 4, Art. no. 1032, 2021, doi: 10.3390/s21041032."]
json.dump(dict(title=TITLE,abstract=ABSTRACT,keywords=KEYWORDS,blocks=blocks,refs=refs),open('paper.json','w'),ensure_ascii=False)
print(len(blocks), len(ABSTRACT.split()))
