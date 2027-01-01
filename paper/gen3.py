import json, struct
from renum import renumber
import n4b as n4
B=n4.B; EX=json.load(open('extras.json'))
old=json.load(open('paper_sn_old_backup.json'))['refs']
new=[
"Mahmoud MM, Elshoush HT (2022) Enhancing LSB using binary message size encoding for high capacity, transparent and secure audio steganography—an innovative approach. IEEE Access 10:29954–29971. https://doi.org/10.1109/ACCESS.2022.3155146",
"Ying K, Wang R, Lin Y, Yan D (2021) Adaptive audio steganography based on improved syndrome-trellis codes. IEEE Access 9:11705–11715. https://doi.org/10.1109/ACCESS.2021.3050004",
"Al Sibahee MA, Abduljabbar ZA, Luo C, Zhang J, Huang Y, Abduljaleel IQ, Ma J, Nyangaresi VO (2024) Hiding scrambled text messages in speech signals using a lightweight hyperchaotic map and conditional LSB mechanism. PLoS ONE 19(1):e0296469. https://doi.org/10.1371/journal.pone.0296469",
"Nasr MA, El-Shafai W, El-Rabaie E-SM, El-Fishawy AS, El-Hoseny HM, Abd El-Samie FE, Abdel-Salam N (2024) A robust audio steganography technique based on image encryption using different chaotic maps. Sci Rep 14:22054. https://doi.org/10.1038/s41598-024-70940-3",
"Xi J, Xia Z, Zhang W, Xie Y, Zhao L (2025) Diffusion-based model for audio steganography. Electronics 14(20):4019. https://doi.org/10.3390/electronics14204019",
"Charfeddine M, Mezghani E, Masmoudi S, Ben Amar C, Alhumyani H (2022) Audio watermarking for security and non-security applications. IEEE Access 10:12654–12677. https://doi.org/10.1109/ACCESS.2022.3145950",
"Zhang H, Yang J, Gao F, Yuan J (2024) InSeC: steganalysis model based on inter-codeword sensitivity caption for compressed speech streams. IEEE Access 12:192251–192263. https://doi.org/10.1109/ACCESS.2024.3519094",
"Wang J, Yang J, Gao F, Xu P (2022) Steganalysis of compressed speech based on global and local correlation mining. IEEE Access 10:78472–78483. https://doi.org/10.1109/ACCESS.2022.3194051",
"Wang K, Gao F, Yang J, Zhang H (2025) E-SWAN: efficient sliding window analysis network for real-time speech steganography detection. Comput Mater Contin 82(3):4797–4820. https://doi.org/10.32604/cmc.2025.060042",
"Tian H, Wang H, Quan H, Mazurczyk W, Chang C-C (2023) FedSpy: a secure collaborative speech steganalysis framework based on federated learning. Electronics 12(13):2854. https://doi.org/10.3390/electronics12132854"]
new+= [
"Elsadig MA, Gafar A (2022) Covert channel detection: machine learning approaches. IEEE Access 10:38391–38405. https://doi.org/10.1109/ACCESS.2022.3164392",
"Zhang F, Dong Y, Sun H (2024) Research on key technologies of image steganography based on simultaneous deception of vision and deep learning models. Appl Sci 14(22):10458. https://doi.org/10.3390/app142210458",
"Krishnan AA, Ramesh Y, Urs U, Arakeri M (2025) Audio-in-image steganography using analysis and resynthesis sound spectrograph. IEEE Access 13:75180–75189. https://doi.org/10.1109/ACCESS.2025.3563781",
"Hemis M, Kheddar H, Ghanem MC, Boudraa B (2025) Hierarchical graph neural network for compressed speech steganalysis. Array 28:100510. https://doi.org/10.1016/j.array.2025.100510",
"Ramyashree, Venugopala PS, Raghavendra S, Kubihal VS (2025) Enhancing secure medical data communication through integration of LSB and DCT for robust analysis in image steganography. IEEE Access 13:1566–1580. https://doi.org/10.1109/ACCESS.2024.3522957",
"Yamni M, Daoui A, Karmouni H, Sayyouri M, Qjidaa H, Motahhir S, et al (2023) An efficient watermarking algorithm for digital audio data in security applications. Sci Rep 13. https://doi.org/10.1038/s41598-023-45619-w",
"Shehab DA, Alhaddad MJ (2022) Comprehensive survey of multimedia steganalysis: techniques, evaluations, and trends in future research. Symmetry 14(1):117. https://doi.org/10.3390/sym14010117",
"Luo W, Wei K, Li Q, Ye M, Tan S, Tang W, Huang J (2024) A comprehensive survey of digital image steganography and steganalysis. APSIPA Trans Signal Inf Process 13(1):e30. https://doi.org/10.1561/116.20240038",
"Apau R, Asante M, Twum F, Hayfron-Acquah JB, Peasah KO (2024) Image steganography techniques for resisting statistical steganalysis attacks: a systematic literature review. PLoS ONE 19(9):e0308807. https://doi.org/10.1371/journal.pone.0308807",
"Fan H, Jin C, Li M (2025) AGASI: a generative adversarial network-based approach to strengthening adversarial image steganography. Entropy 27(3):282. https://doi.org/10.3390/e27030282",
"Zhou Y, Wang N, Hong X, Peng Y, Shao S (2025) Deep learning-based image steganography with latent space embedding and smart decoder selection. Entropy 27(12):1223. https://doi.org/10.3390/e27121223"]

new+= [
"Firdaus DT, De La Croix NJ, Ahmad T, Mukanyiligira D, Sibomana L (2025) Steganographic model to conceal the secret data in audio files utilizing a fourfold paradigm: interpolation, multi-layering, optimized sample space, and smoothing. J Saf Sci Resil 6:138–149. https://doi.org/10.1016/j.jnlssr.2024.09.004",
"Revathi K, Kaja Mohideen S, Tamilselvan L (2025) Efficient audio steganography using bit comparison and substitution algorithms for improved embedding capacity. Informatica 49(21):179–198. https://doi.org/10.31449/inf.v49i21.6957",
"Hamdi AA, Eyssa AA, Abdalla MI, ElAffendi M, AlQahtani AAS, Ateya AA, Elsayed RA (2025) Improving audio steganography transmission over various wireless channels. J Sens Actuator Netw 14(6):106. https://doi.org/10.3390/jsan14060106",
"Li J, Wang K, Jia X (2023) A coverless audio steganography based on generative adversarial networks. Electronics 12(5):1253. https://doi.org/10.3390/electronics12051253",
"Sun C, Abdullah A, Samian N, Roslan NA (2025) Frame-wise steganalysis based on mask-gating attention and deep residual bilinear interaction mechanisms for low-bit-rate speech streams. J Cybersecur Priv 5(3):54. https://doi.org/10.3390/jcp5030054",
"Ntivuguruzwa JDLC, Ahmad T (2023) A convolutional neural network to detect possible hidden data in spatial domain images. Cybersecurity 6:23. https://doi.org/10.1186/s42400-023-00156-x",
"Tabares-Soto R, Arteaga-Arteaga HB, Mora-Rubio A, Bravo-Ortíz MA, Arias-Garzón D, Alzate Grisales JA, Burbano Jacome A, Orozco-Arias S, Isaza G, Ramos Pollan R (2021) Strategy to improve the accuracy of convolutional neural network architectures applied to digital image steganalysis in the spatial domain. PeerJ Comput Sci 7:e451. https://doi.org/10.7717/peerj-cs.451",
"Alobaidi T, Mikhael W (2023) An adaptive steganography insertion technique based on wavelet transform. J Eng Appl Sci 70:144. https://doi.org/10.1186/s44147-023-00300-x",
"Kadebu P, Shoniwa RTR, Zvarevashe K, Mukwazvure A, Mapanga I, Thusabantu NF, Gotora TT (2023) A hybrid machine learning approach for analysis of stegomalware. Int J Ind Eng Oper Manag 5(2):104–117. https://doi.org/10.1108/IJIEOM-01-2023-0011"]
new+= [
"Thuraka SP, Shaik MB (2025) Integrating hybrid encryption and deep learning for robust audio steganography and audio genre classification. Trait Signal 42(5):2853–2864. https://doi.org/10.18280/ts.420535",
"Wojtuń J, Piotrowski Z (2021) Synchronization of acoustic signals for steganographic transmission. Sensors 21(10):3379. https://doi.org/10.3390/s21103379"]
refs_old=old+new
def png(path):
    with open(path,'rb') as f: d=f.read(24)
    return struct.unpack('>II',d[16:24])
FN=dict(qsweep='fig_qsweep',gstdm='fig_gstdm',block='fig_block',delta='fig_deltamap',wave='fig_wave',pesq='fig_pesq',ber='fig_ber_attacks',trade='fig_tradeoff',cap='fig_capacity',sa='fig_steganalysis')
blocks=[]
for b in B:
    b=list(b)
    if b[0] in ('p','eq'): b[1]=b[1].replace('{EMB}',f"{EX['timing_embed_ms']:.1f}").replace('{EXT}',f"{EX['timing_extract_ms']:.1f}")
    if b[0]=='fig':
        fn=FN[b[1]]+'.png'; w,h=png('figs/'+fn); b+=[w,h,fn]
    blocks.append(b)
nb,refs,mp=renumber(blocks,refs_old)
P=dict(title=n4.TITLE,abstract=n4.ABSTRACT,keywords=n4.KEYWORDS.replace(';',','),blocks=nb,refs=refs)
json.dump(P,open('paper_sn.json','w'),ensure_ascii=False)
print('refs',len(refs),'abstract words',len(n4.ABSTRACT.split()),'blocks',len(nb))
