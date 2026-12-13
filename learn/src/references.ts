import type { Reference } from './theory';

// One registry for the whole course. Every entry was checked against the paper's own page
// (title, authors, year, venue) before it was added, and a lesson may only attribute to a
// paper what was read in it. Classic, canonical sources are preferred; a recent paper is
// listed only where no classic covers the point.
const REGISTRY = {
  // information theory and statistics of language
  shannon1948: { authors: 'Claude E. Shannon', year: 1948, title: 'A Mathematical Theory of Communication', venue: 'Bell System Technical Journal 27(3), 379–423', url: 'https://doi.org/10.1002/j.1538-7305.1948.tb01338.x' },
  shannon1951: { authors: 'Claude E. Shannon', year: 1951, title: 'Prediction and Entropy of Printed English', venue: 'Bell System Technical Journal 30(1), 50–64', url: 'https://doi.org/10.1002/j.1538-7305.1951.tb01366.x' },
  cover2006: { authors: 'Thomas M. Cover and Joy A. Thomas', year: 2006, title: 'Elements of Information Theory', venue: 'Wiley, 2nd edition (book)', url: 'https://doi.org/10.1002/047174882X' },
  zipf1949: { authors: 'George Kingsley Zipf', year: 1949, title: 'Human Behavior and the Principle of Least Effort', venue: 'Addison-Wesley Press (book)' },

  // language models and the Transformer
  bengio2003: { authors: 'Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin', year: 2003, title: 'A Neural Probabilistic Language Model', venue: 'Journal of Machine Learning Research 3, 1137–1155', url: 'https://www.jmlr.org/papers/v3/bengio03a.html' },
  vaswani2017: { authors: 'Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin', year: 2017, title: 'Attention Is All You Need', venue: 'NeurIPS 2017', url: 'https://arxiv.org/abs/1706.03762' },
  press2017: { authors: 'Ofir Press and Lior Wolf', year: 2017, title: 'Using the Output Embedding to Improve Language Models', venue: 'EACL 2017', url: 'https://arxiv.org/abs/1608.05859' },
  radford2019: { authors: 'Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever', year: 2019, title: 'Language Models are Unsupervised Multitask Learners', venue: 'OpenAI technical report (the GPT-2 paper)', url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf' },

  radford2018: { authors: 'Alec Radford, Karthik Narasimhan, Tim Salimans and Ilya Sutskever', year: 2018, title: 'Improving Language Understanding by Generative Pre-Training', venue: 'OpenAI technical report (the GPT-1 paper)', url: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf' },

  mikolov2013: { authors: 'Tomas Mikolov, Kai Chen, Greg Corrado and Jeffrey Dean', year: 2013, title: 'Efficient Estimation of Word Representations in Vector Space', venue: 'arXiv preprint 1301.3781', url: 'https://arxiv.org/abs/1301.3781' },

  // residual connections and normalisation
  he2016: { authors: 'Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun', year: 2016, title: 'Deep Residual Learning for Image Recognition', venue: 'CVPR 2016', url: 'https://arxiv.org/abs/1512.03385' },
  he2016identity: { authors: 'Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun', year: 2016, title: 'Identity Mappings in Deep Residual Networks', venue: 'ECCV 2016', url: 'https://arxiv.org/abs/1603.05027' },
  ba2016: { authors: 'Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton', year: 2016, title: 'Layer Normalization', venue: 'arXiv preprint 1607.06450', url: 'https://arxiv.org/abs/1607.06450' },
  zhang2019: { authors: 'Biao Zhang and Rico Sennrich', year: 2019, title: 'Root Mean Square Layer Normalization', venue: 'NeurIPS 2019', url: 'https://arxiv.org/abs/1910.07467' },
  xiong2020: { authors: 'Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang and Tie-Yan Liu', year: 2020, title: 'On Layer Normalization in the Transformer Architecture', venue: 'ICML 2020', url: 'https://arxiv.org/abs/2002.04745' },

  // reading the residual stream
  elhage2021: { authors: 'Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph and 20 others', year: 2021, title: 'A Mathematical Framework for Transformer Circuits', venue: 'Transformer Circuits Thread (online article)', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
  nostalgebraist2020: { authors: 'nostalgebraist', year: 2020, title: 'interpreting GPT: the logit lens', venue: 'LessWrong (online article)', url: 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens' },
  belrose2023: { authors: 'Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman and Jacob Steinhardt', year: 2023, title: 'Eliciting Latent Predictions from Transformers with the Tuned Lens', venue: 'arXiv preprint 2303.08112', url: 'https://arxiv.org/abs/2303.08112' },

  // attention and position
  bahdanau2014: { authors: 'Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio', year: 2014, title: 'Neural Machine Translation by Jointly Learning to Align and Translate', venue: 'arXiv preprint 1409.0473 (ICLR 2015)', url: 'https://arxiv.org/abs/1409.0473' },
  shaw2018: { authors: 'Peter Shaw, Jakob Uszkoreit and Ashish Vaswani', year: 2018, title: 'Self-Attention with Relative Position Representations', venue: 'NAACL-HLT 2018', url: 'https://doi.org/10.18653/v1/n18-2074' },
  su2021: { authors: 'Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen and Yunfeng Liu', year: 2021, title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding', venue: 'arXiv preprint 2104.09864 (later in Neurocomputing, 2024)', url: 'https://arxiv.org/abs/2104.09864' },
  haviv2022: { authors: 'Adi Haviv, Ori Ram, Ofir Press, Peter Izsak and Omer Levy', year: 2022, title: 'Transformer Language Models without Positional Encodings Still Learn Positional Information', venue: 'Findings of EMNLP 2022', url: 'https://doi.org/10.18653/v1/2022.findings-emnlp.99' },
  peng2024: { authors: 'Bowen Peng, Jeffrey Quesnelle, Honglu Fan and Enrico Shippole', year: 2024, title: 'YaRN: Efficient Context Window Extension of Large Language Models', venue: 'ICLR 2024', url: 'https://arxiv.org/abs/2309.00071' },
  shazeer2019: { authors: 'Noam Shazeer', year: 2019, title: 'Fast Transformer Decoding: One Write-Head is All You Need', venue: 'arXiv preprint 1911.02150', url: 'https://arxiv.org/abs/1911.02150' },
  ainslie2023: { authors: 'Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón and Sumit Sanghai', year: 2023, title: 'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints', venue: 'EMNLP 2023', url: 'https://doi.org/10.18653/v1/2023.emnlp-main.298' },
  henry2020: { authors: 'Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen', year: 2020, title: 'Query-Key Normalization for Transformers', venue: 'Findings of EMNLP 2020', url: 'https://doi.org/10.18653/v1/2020.findings-emnlp.379' },
  clark2019: { authors: 'Kevin Clark, Urvashi Khandelwal, Omer Levy and Christopher D. Manning', year: 2019, title: 'What Does BERT Look At? An Analysis of BERT’s Attention', venue: 'BlackboxNLP Workshop at ACL 2019', url: 'https://doi.org/10.18653/v1/w19-4828' },
  michel2019: { authors: 'Paul Michel, Omer Levy and Graham Neubig', year: 2019, title: 'Are Sixteen Heads Really Better than One?', venue: 'NeurIPS 2019', url: 'https://arxiv.org/abs/1905.10650' },
  jain2019: { authors: 'Sarthak Jain and Byron C. Wallace', year: 2019, title: 'Attention is not Explanation', venue: 'NAACL-HLT 2019', url: 'https://doi.org/10.18653/v1/n19-1357' },

  // the feed-forward layer and mixtures of experts
  dauphin2017: { authors: 'Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier', year: 2017, title: 'Language Modeling with Gated Convolutional Networks', venue: 'ICML 2017', url: 'https://arxiv.org/abs/1612.08083' },
  hendrycks2016: { authors: 'Dan Hendrycks and Kevin Gimpel', year: 2016, title: 'Gaussian Error Linear Units (GELUs)', venue: 'arXiv preprint 1606.08415', url: 'https://arxiv.org/abs/1606.08415' },
  elfwing2018: { authors: 'Stefan Elfwing, Eiji Uchibe and Kenji Doya', year: 2018, title: 'Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning', venue: 'Neural Networks 107, 3–11', url: 'https://doi.org/10.1016/j.neunet.2017.12.012' },
  ramachandran2017: { authors: 'Prajit Ramachandran, Barret Zoph and Quoc V. Le', year: 2017, title: 'Searching for Activation Functions', venue: 'arXiv preprint 1710.05941', url: 'https://arxiv.org/abs/1710.05941' },
  shazeer2020: { authors: 'Noam Shazeer', year: 2020, title: 'GLU Variants Improve Transformer', venue: 'arXiv preprint 2002.05202', url: 'https://arxiv.org/abs/2002.05202' },
  geva2021: { authors: 'Mor Geva, Roei Schuster, Jonathan Berant and Omer Levy', year: 2021, title: 'Transformer Feed-Forward Layers Are Key-Value Memories', venue: 'EMNLP 2021', url: 'https://doi.org/10.18653/v1/2021.emnlp-main.446' },
  jacobs1991: { authors: 'Robert A. Jacobs, Michael I. Jordan, Steven J. Nowlan and Geoffrey E. Hinton', year: 1991, title: 'Adaptive Mixtures of Local Experts', venue: 'Neural Computation 3(1), 79–87', url: 'https://doi.org/10.1162/neco.1991.3.1.79' },
  shazeer2017: { authors: 'Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton and Jeff Dean', year: 2017, title: 'Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer', venue: 'ICLR 2017', url: 'https://arxiv.org/abs/1701.06538' },
  fedus2022: { authors: 'William Fedus, Barret Zoph and Noam Shazeer', year: 2022, title: 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity', venue: 'Journal of Machine Learning Research 23(120), 1–39', url: 'https://arxiv.org/abs/2101.03961' },
  bengio2013: { authors: 'Yoshua Bengio, Nicholas Léonard and Aaron Courville', year: 2013, title: 'Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation', venue: 'arXiv preprint 1308.3432', url: 'https://arxiv.org/abs/1308.3432' },

  // training on sequences
  williams1989: { authors: 'Ronald J. Williams and David Zipser', year: 1989, title: 'A Learning Algorithm for Continually Running Fully Recurrent Neural Networks', venue: 'Neural Computation 1(2), 270–280', url: 'https://doi.org/10.1162/neco.1989.1.2.270' },
  bengio2015: { authors: 'Samy Bengio, Oriol Vinyals, Navdeep Jaitly and Noam Shazeer', year: 2015, title: 'Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks', venue: 'NeurIPS 2015', url: 'https://arxiv.org/abs/1506.03099' },

  // optimisation
  kingma2015: { authors: 'Diederik P. Kingma and Jimmy Ba', year: 2015, title: 'Adam: A Method for Stochastic Optimization', venue: 'ICLR 2015', url: 'https://arxiv.org/abs/1412.6980' },
  loshchilov2019: { authors: 'Ilya Loshchilov and Frank Hutter', year: 2019, title: 'Decoupled Weight Decay Regularization', venue: 'ICLR 2019', url: 'https://arxiv.org/abs/1711.05101' },
  loshchilov2017: { authors: 'Ilya Loshchilov and Frank Hutter', year: 2017, title: 'SGDR: Stochastic Gradient Descent with Warm Restarts', venue: 'ICLR 2017', url: 'https://arxiv.org/abs/1608.03983' },
  pascanu2013: { authors: 'Razvan Pascanu, Tomas Mikolov and Yoshua Bengio', year: 2013, title: 'On the difficulty of training Recurrent Neural Networks', venue: 'ICML 2013', url: 'https://proceedings.mlr.press/v28/pascanu13.html' },
  micikevicius2018: { authors: 'Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh and Hao Wu', year: 2018, title: 'Mixed Precision Training', venue: 'ICLR 2018', url: 'https://arxiv.org/abs/1710.03740' },
  khandelwal2018: { authors: 'Urvashi Khandelwal, He He, Peng Qi and Dan Jurafsky', year: 2018, title: 'Sharp Nearby, Fuzzy Far Away: How Neural Language Models Use Context', venue: 'ACL 2018', url: 'https://doi.org/10.18653/v1/p18-1027' },

  // choosing the next token
  hinton2015: { authors: 'Geoffrey Hinton, Oriol Vinyals and Jeff Dean', year: 2015, title: 'Distilling the Knowledge in a Neural Network', venue: 'arXiv preprint 1503.02531', url: 'https://arxiv.org/abs/1503.02531' },
  bucila2006: { authors: 'Cristian Buciluǎ, Rich Caruana and Alexandru Niculescu-Mizil', year: 2006, title: 'Model compression', venue: 'KDD 2006', url: 'https://doi.org/10.1145/1150402.1150464' },
  sanh2019: { authors: 'Victor Sanh, Lysandre Debut, Julien Chaumond and Thomas Wolf', year: 2019, title: 'DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter', venue: 'arXiv preprint 1910.01108', url: 'https://arxiv.org/abs/1910.01108' },
  fan2018: { authors: 'Angela Fan, Mike Lewis and Yann Dauphin', year: 2018, title: 'Hierarchical Neural Story Generation', venue: 'ACL 2018', url: 'https://doi.org/10.18653/v1/p18-1082' },
  holtzman2020: { authors: 'Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes and Yejin Choi', year: 2020, title: 'The Curious Case of Neural Text Degeneration', venue: 'ICLR 2020', url: 'https://arxiv.org/abs/1904.09751' },
  keskar2019: { authors: 'Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney, Caiming Xiong and Richard Socher', year: 2019, title: 'CTRL: A Conditional Transformer Language Model for Controllable Generation', venue: 'arXiv preprint 1909.05858', url: 'https://arxiv.org/abs/1909.05858' },

  // adapting a pretrained model
  howard2018: { authors: 'Jeremy Howard and Sebastian Ruder', year: 2018, title: 'Universal Language Model Fine-tuning for Text Classification', venue: 'ACL 2018', url: 'https://doi.org/10.18653/v1/p18-1031' },
  devlin2019: { authors: 'Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova', year: 2019, title: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding', venue: 'NAACL 2019', url: 'https://doi.org/10.18653/v1/n19-1423' },
  kirkpatrick2017: { authors: 'James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins and 9 others', year: 2017, title: 'Overcoming catastrophic forgetting in neural networks', venue: 'Proceedings of the National Academy of Sciences 114(13), 3521–3526', url: 'https://doi.org/10.1073/pnas.1611835114' },
  wei2022: { authors: 'Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai and Quoc V. Le', year: 2022, title: 'Finetuned Language Models Are Zero-Shot Learners', venue: 'ICLR 2022', url: 'https://arxiv.org/abs/2109.01652' },
  hu2022: { authors: 'Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen', year: 2022, title: 'LoRA: Low-Rank Adaptation of Large Language Models', venue: 'ICLR 2022', url: 'https://arxiv.org/abs/2106.09685' },
  houlsby2019: { authors: 'Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan and Sylvain Gelly', year: 2019, title: 'Parameter-Efficient Transfer Learning for NLP', venue: 'ICML 2019', url: 'https://arxiv.org/abs/1902.00751' },
  li2018: { authors: 'Chunyuan Li, Heerad Farkhoor, Rosanne Liu and Jason Yosinski', year: 2018, title: 'Measuring the Intrinsic Dimension of Objective Landscapes', venue: 'ICLR 2018', url: 'https://arxiv.org/abs/1804.08838' },
  aghajanyan2021: { authors: 'Armen Aghajanyan, Sonal Gupta and Luke Zettlemoyer', year: 2021, title: 'Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning', venue: 'ACL 2021', url: 'https://arxiv.org/abs/2012.13255' },

  // learning from preferences
  rafailov2023: { authors: 'Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning and Chelsea Finn', year: 2023, title: 'Direct Preference Optimization: Your Language Model is Secretly a Reward Model', venue: 'NeurIPS 2023', url: 'https://arxiv.org/abs/2305.18290' },
  bradley1952: { authors: 'Ralph Allan Bradley and Milton E. Terry', year: 1952, title: 'Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons', venue: 'Biometrika 39(3/4), 324–345', url: 'https://doi.org/10.1093/biomet/39.3-4.324' },
  christiano2017: { authors: 'Paul F. Christiano, Jan Leike, Tom B. Brown, Miljan Martic, Shane Legg and Dario Amodei', year: 2017, title: 'Deep Reinforcement Learning from Human Preferences', venue: 'NeurIPS 2017', url: 'https://arxiv.org/abs/1706.03741' },
  ouyang2022: { authors: 'Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright and 15 others', year: 2022, title: 'Training Language Models to Follow Instructions with Human Feedback', venue: 'NeurIPS 2022', url: 'https://arxiv.org/abs/2203.02155' },

  // learning from a reward
  williams1992: { authors: 'Ronald J. Williams', year: 1992, title: 'Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning', venue: 'Machine Learning 8, 229–256', url: 'https://doi.org/10.1007/BF00992696' },
  sutton1999: { authors: 'Richard S. Sutton, David McAllester, Satinder Singh and Yishay Mansour', year: 1999, title: 'Policy Gradient Methods for Reinforcement Learning with Function Approximation', venue: 'NeurIPS 1999', url: 'https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf' },
  schulman2015: { authors: 'John Schulman, Sergey Levine, Philipp Moritz, Michael I. Jordan and Pieter Abbeel', year: 2015, title: 'Trust Region Policy Optimization', venue: 'ICML 2015', url: 'https://arxiv.org/abs/1502.05477' },
  schulman2016: { authors: 'John Schulman, Philipp Moritz, Sergey Levine, Michael I. Jordan and Pieter Abbeel', year: 2016, title: 'High-Dimensional Continuous Control Using Generalized Advantage Estimation', venue: 'ICLR 2016', url: 'https://arxiv.org/abs/1506.02438' },
  schulman2017: { authors: 'John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov', year: 2017, title: 'Proximal Policy Optimization Algorithms', venue: 'arXiv preprint 1707.06347', url: 'https://arxiv.org/abs/1707.06347' },
  shao2024: { authors: 'Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu and Daya Guo', year: 2024, title: 'DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models', venue: 'arXiv preprint 2402.03300', url: 'https://arxiv.org/abs/2402.03300' },
  minimax2025: { authors: 'MiniMax (Aili Chen, Aonian Li, Bangwei Gong, Binyang Jiang and 122 others)', year: 2025, title: 'MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention', venue: 'arXiv preprint 2506.13585', url: 'https://arxiv.org/abs/2506.13585' },
  cai2024: { authors: 'Zheng Cai, Maosong Cao, Haojiong Chen, Kai Chen, Keyu Chen and 95 others', year: 2024, title: 'InternLM2 Technical Report', venue: 'arXiv preprint 2403.17297', url: 'https://arxiv.org/abs/2403.17297' },

  // tokenization
  gage1994: { authors: 'Philip Gage', year: 1994, title: 'A New Algorithm for Data Compression', venue: 'C Users Journal 12(2), 23–38' },
  sennrich2016: { authors: 'Rico Sennrich, Barry Haddow and Alexandra Birch', year: 2016, title: 'Neural Machine Translation of Rare Words with Subword Units', venue: 'ACL 2016', url: 'https://arxiv.org/abs/1508.07909' },
  kudo2018: { authors: 'Taku Kudo', year: 2018, title: 'Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates', venue: 'ACL 2018', url: 'https://arxiv.org/abs/1804.10959' },
  kudo2018sentencepiece: { authors: 'Taku Kudo and John Richardson', year: 2018, title: 'SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing', venue: 'EMNLP 2018, System Demonstrations', url: 'https://doi.org/10.18653/v1/d18-2012' },
  schuster2012: { authors: 'Mike Schuster and Kaisuke Nakajima', year: 2012, title: 'Japanese and Korean voice search', venue: 'ICASSP 2012', url: 'https://doi.org/10.1109/icassp.2012.6289079' },
  wu2016: { authors: 'Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V. Le, Mohammad Norouzi and 26 others', year: 2016, title: 'Google’s Neural Machine Translation System: Bridging the Gap between Human and Machine Translation', venue: 'arXiv preprint 1609.08144', url: 'https://arxiv.org/abs/1609.08144' },
  zouhar2023: { authors: 'Vilém Zouhar, Clara Meister, Juan Luis Gastaldi, Li Du, Tim Vieira, Mrinmaya Sachan and Ryan Cotterell', year: 2023, title: 'A Formal Perspective on Byte-Pair Encoding', venue: 'Findings of ACL 2023', url: 'https://arxiv.org/abs/2306.16837' },
  bostrom2020: { authors: 'Kaj Bostrom and Greg Durrett', year: 2020, title: 'Byte Pair Encoding is Suboptimal for Language Model Pretraining', venue: 'Findings of EMNLP 2020', url: 'https://arxiv.org/abs/2004.03720' },
  xue2022: { authors: 'Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts and Colin Raffel', year: 2022, title: 'ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models', venue: 'TACL 2022', url: 'https://arxiv.org/abs/2105.13626' },

  // tools and rewards
  yao2023: { authors: 'Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan and Yuan Cao', year: 2023, title: 'ReAct: Synergizing Reasoning and Acting in Language Models', venue: 'ICLR 2023', url: 'https://arxiv.org/abs/2210.03629' },
  schick2023: { authors: 'Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda and Thomas Scialom', year: 2023, title: 'Toolformer: Language Models Can Teach Themselves to Use Tools', venue: 'NeurIPS 2023', url: 'https://arxiv.org/abs/2302.04761' },
  ng1999: { authors: 'Andrew Y. Ng, Daishi Harada and Stuart Russell', year: 1999, title: 'Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping', venue: 'ICML 1999, 278–287' },
  amodei2016: { authors: 'Dario Amodei, Chris Olah, Jacob Steinhardt, Paul Christiano, John Schulman and Dan Mané', year: 2016, title: 'Concrete Problems in AI Safety', venue: 'arXiv preprint 1606.06565', url: 'https://arxiv.org/abs/1606.06565' },

  // evaluation
  clark2018: { authors: 'Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord', year: 2018, title: 'Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge', venue: 'arXiv preprint 1803.05457', url: 'https://arxiv.org/abs/1803.05457' },
  brown2020: { authors: 'Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan and 26 others', year: 2020, title: 'Language Models are Few-Shot Learners', venue: 'NeurIPS 2020 (the GPT-3 paper)', url: 'https://arxiv.org/abs/2005.14165' },
  huang2023: { authors: 'Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang and 8 others', year: 2023, title: 'C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models', venue: 'NeurIPS 2023', url: 'https://arxiv.org/abs/2305.08322' },
  biderman2024: { authors: 'Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow and 25 others', year: 2024, title: 'Lessons from the Trenches on Reproducible Evaluation of Language Models', venue: 'arXiv preprint 2405.14782', url: 'https://arxiv.org/abs/2405.14782' },
  sclar2024: { authors: 'Melanie Sclar, Yejin Choi, Yulia Tsvetkov and Alane Suhr', year: 2024, title: 'Quantifying Language Models’ Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting', venue: 'ICLR 2024', url: 'https://arxiv.org/abs/2310.11324' },
  zheng2024: { authors: 'Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou and Minlie Huang', year: 2024, title: 'Large Language Models Are Not Robust Multiple Choice Selectors', venue: 'ICLR 2024', url: 'https://arxiv.org/abs/2309.03882' },
  mcnemar1947: { authors: 'Quinn McNemar', year: 1947, title: 'Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages', venue: 'Psychometrika 12(2), 153–157', url: 'https://doi.org/10.1007/BF02295996' },
  dietterich1998: { authors: 'Thomas G. Dietterich', year: 1998, title: 'Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms', venue: 'Neural Computation 10(7), 1895–1923', url: 'https://doi.org/10.1162/089976698300017197' },
} satisfies Record<string, Omit<Reference, 'id'>>;

export type ReferenceId = keyof typeof REGISTRY;

/** A lesson's reference list, numbered in the order given (the order of its reading list). */
export function pickReferences(ids: ReferenceId[]): Reference[] {
  return ids.map(id => ({ id, ...REGISTRY[id] }));
}
