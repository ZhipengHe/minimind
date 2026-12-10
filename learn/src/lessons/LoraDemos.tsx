import { resultChecks } from '../components';

export type SetName = 'held_out_medical' | 'general_conversations' | 'pretraining_texts';
export interface Scored { loss: number; loss_standard_error: number; loss_per_token: number; change: number; change_standard_error: number }
export type Scores = Record<SetName, Scored>;

// English for the displayed replies, keyed by the text shown, so that a rerun which changes a reply drops its line.
const ENGLISH: Record<string, string> = {
  "你是谁？":
    "Who are you?",
  "我是由jingyaogong创建的高效小参数AI模型，专注于提供精准、快速的信息和帮助。":
    "I am an efficient small-parameter AI model created by jingyaogong, focused on giving accurate and fast information and help.",
  "前列腺炎的发病病因是什么":
    "What causes prostatitis?",
  "前列腺炎的发病病因主要包括以下几点：\n\n1. **遗传因素**：前列腺炎是由遗传因素引起的，主要由家族中有继发性前列腺炎的个体所致。遗传在前列腺炎的发病中起着重要作用。\n\n2. **免疫系统**：免疫系统对前列腺炎的反应是免":
    "The causes of prostatitis mainly include the following: 1. **Genetic factors**: prostatitis is caused by genetic factors, mainly brought about by individuals in the family who have secondary prostatitis. Heredity plays an important part in the onset of prostatitis. 2. **Immune system**: the immune system’s response to prostatitis is imm",
  "我是由jingyao giant 创造的高效小参数AI模型，专注于提供精准、快速的信息和帮助。":
    "I am an efficient small-parameter AI model created by jingyao giant, focused on giving accurate and fast information and help.",
  "您好，我是 MiniMind，一个由 Jingyao Gong 开发的人工智能助手。我的主要职责是回答用户的问题并提供有用的帮助。":
    "Hello, I am MiniMind, an artificial intelligence assistant developed by Jingyao Gong. My main duty is to answer users’ questions and give useful help.",
  "前列腺炎是一种由前列腺分泌的炎症性疾病，主要特征是前列腺组织的炎症和炎症。":
    "Prostatitis is an inflammatory disease secreted by the prostate, whose main feature is inflammation and inflammation of the prostate tissue.",
  "我很抱歉听到您被诊断为某种疾病。然而，我并没有提供任何关于疾病或疾病的信息。我只能尽力帮助你。请记住，我只能提供一些关于如何诊断和治疗疾病的信息。":
    "I am sorry to hear that you have been diagnosed with some disease. However, I have not provided any information about the disease or the disease. I can only do my best to help you. Please remember that I can only give some information on how to diagnose and treat diseases.",
  "前列腺炎是一种常见的男性疾病，主要是由于前列腺液体积聚在前列腺组织中引起的。前列腺炎的发病原因主要有以下几点：\n\n1. 前列腺炎：这是最常见的原因，主要是由于前列腺炎引起的前列腺组织炎症。前列腺炎的症状可能包括尿频、":
    "Prostatitis is a common disease in men, mainly caused by prostatic fluid collecting in the prostate tissue. The causes of prostatitis are mainly the following: 1. Prostatitis: this is the most common cause, mainly inflammation of the prostate tissue caused by prostatitis. The symptoms of prostatitis may include frequent urination,",
  "您好，我是 MiniMind，由 Jingyao Gong 开发，旨在为用户提供智能化的回答和帮助。":
    "Hello, I am MiniMind, developed by Jingyao Gong, meant to give users intelligent answers and help.",
  "我是由jingyaogong创建的高效小参数AI模型。":
    "I am an efficient small-parameter AI model created by jingyaogong.",
  "前列腺炎是一种常见的前列腺疾病，主要是由于前列腺炎引起的。前列腺炎的发病原因主要有以下几点：\n\n1. 前列腺炎：这是最常见的前列腺炎类型，主要是前列腺炎。前列腺炎通常由前列腺炎引起，如前列腺炎、前列腺炎等。":
    "Prostatitis is a common disease of the prostate, mainly caused by prostatitis. The causes of prostatitis are mainly the following: 1. Prostatitis: this is the most common type of prostatitis, mainly prostatitis. Prostatitis is usually caused by prostatitis, such as prostatitis, prostatitis and so on.",
  "我是MiniMind，一个由jingyaogong创建的高效小参数AI模型。我可以帮助你解决各种问题，包括编程、数学、语言、逻辑推理等。如果你有任何问题，我会尽力为你提供帮助。":
    "I am MiniMind, an efficient small-parameter AI model created by jingyaogong. I can help you solve all kinds of problems, including programming, mathematics, language and logical reasoning. If you have any question, I will do my best to help you.",
  "前列腺炎是一种常见的男性疾病，主要是由于前列腺炎症引起的。前列腺炎的发病原因主要有以下几点：\n\n1. 前列腺炎：这是最常见的原因，主要是前列腺炎症。前列腺炎会导致前列腺组织的炎症，进而引发前列腺炎。\n\n2. 前列":
    "Prostatitis is a common disease in men, mainly caused by inflammation of the prostate. The causes of prostatitis are mainly the following: 1. Prostatitis: this is the most common cause, mainly inflammation of the prostate. Prostatitis leads to inflammation of the prostate tissue, which in turn causes prostatitis. 2. Pros",
};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

// A reply or question in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'lora.json',
  problems: data => {
    const writers = (data as { writers: { replies: { question: string; text: string }[] }[] }).writers;
    const texts = writers.flatMap(w => w.replies.flatMap(r => [shownText(r.question), shownText(r.text)]));
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for: ${t.slice(0, 40)}`);
  },
});
