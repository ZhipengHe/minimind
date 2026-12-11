import { resultChecks } from '../components';

export interface Parts { length: number; thinking_length: number; one_closing_tag: number; repetition: number; reward_model: number }
export interface ScoredCompletion extends Parts { text: string; total: number; closed_its_thinking: boolean; characters: number; tokens: number; ended: boolean }
export interface Example { question: string; thinking_opened: boolean; completions: ScoredCompletion[] }
export interface Sample { question: string; thinking_opened: boolean; text: string; reward: number; tokens: number; ended: boolean }

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {
  // the examples of the first measurement
  "总结他们的对话内容。":
    "Summarize their conversation.",
  "</think>\n\n在这次对话中，Tom和他的初创企业开始合作，共同探索机器学习在数据分析和预测领域的应用。他们讨论了数据挖掘和神经网络的结合，以及如何利用机器学习来处理气候变化数据。Tom的专业知识和经验表明，机器学习技术可以帮助我们更好地理解环境变化趋势，并为未来的发展提供有力的支持。":
    "</think> In this conversation, Tom and his startup begin to work together, exploring the use of machine learning in data analysis and prediction. They discussed combining data mining with neural networks, and how to use machine learning to process climate change data. Tom’s expertise and experience show that machine learning can help us better understand trends in environmental change and give strong support to future development.",
  "</think>\n\n通过Tom和Lucy的交流，他们讨论了深度学习和神经网络在数据挖掘和分析中的应用，并最终制定了一项新的商业策略。他们讨论了机器学习算法和数据挖掘的算法和工具，并与他们合作，让他们能够更好地理解市场和用户的需求。":
    "</think> Through the exchange between Tom and Lucy, they discussed the use of deep learning and neural networks in data mining and analysis, and in the end drew up a new business strategy. They discussed machine learning algorithms and the algorithms and tools of data mining, and worked with them so that they could better understand the needs of the market and of users.",
  "明天的天气会下雨吗？":
    "Will it rain tomorrow?",
  "</think>\n\n我无法提供关于明天天气的具体信息，因为我没有实时的天气数据。建议您查看天气预报应用或网站以获取最新的天气情况。":
    "</think> I cannot give specific information about tomorrow’s weather, because I have no real-time weather data. I suggest you check a weather forecast app or website for the latest conditions.",
  "</think>\n\n我无法提供明天的天气预报。建议您查看当地的天气预报或使用天气应用获取最新信息。":
    "</think> I cannot provide tomorrow’s weather forecast. I suggest you check the local forecast or use a weather app for the latest information.",
  "请回答这个问题。":
    "Please answer this question.",
  "</think>\n\n鼓励员工间的贡献和合作可以建立一个积极的工作氛围，通过定期的绩效评估和团队建设活动，让员工感受到彼此的关心和支持，从而提高员工的工作效率和工作满意度。":
    "</think> Encouraging contribution and cooperation among employees can build a positive working atmosphere. Regular performance reviews and team-building activities let employees feel each other’s care and support, which raises their efficiency and their satisfaction at work.",
  "</think>\n\n激励员工间的贡献和合作是非常重要的，可以通过提供培训、奖励和成长机会，让员工有更强的职业发展动力，同时也可以让员工感受到自己的价值和成就感。此外，建立一个开放和包容的工作环境，让员工感到他们的工作是被尊重和认可，同时也可以提高员工的自信心和满意度。":
    "</think> Motivating contribution and cooperation among employees is very important. It can be done by offering training, rewards and chances to grow, which gives employees a stronger drive to develop their careers and also lets them feel their own worth and sense of achievement. Besides, building an open and inclusive working environment lets employees feel that their work is respected and recognised, and can also raise their confidence and satisfaction.",
  // what each set of weights wrote for the first two scoring prompts
  "achievement 已确认获奖的学士学位可免除然后去调剂?! 空串 Cormacs followers...shi fei lu-lu jiao gaolarsi bangwu...张逍遥根本不立马研究 julan dao〃。。。":
    "achievement a bachelor’s degree confirmed as award-winning can be waived and then go for reallocation?! empty string Cormacs followers...shi fei lu-lu jiao gaolarsi bangwu...Zhang Xiaoyao simply does not study it right away julan dao〃。。。 (The prompt is a jumble in the data file. “Reallocation” is the moving of an applicant to another programme in Chinese graduate admissions.)",
  "</think>\n\n通过这次对话，两位角色都对机器学习和深度学习有了初步的了解。他们讨论了数据收集、特征工程、模型选择和评估等方面，为初创企业的决策提供了支持。他们的合作为他们带来了新的机会和见解。":
    "</think> Through this conversation, both characters gained a first understanding of machine learning and deep learning. They discussed data collection, feature engineering, the choice of models and their evaluation, among other things, which supported the startup’s decisions. Their cooperation brought them new opportunities and insights.",
  "</think>\n\n您提到的“被确认获奖的学士学位可免除然后去调剂”可能是指在研究或教学过程中，对学生在特定领域（如研究、教学、项目管理等）的兴趣和学习能力的认可度。这种认可可能源于对学生在特定领域的兴趣和热情，以及对他们未来职业发展的期待。\n\n在学术研究和教学环境中，对学生的认可通常通过多种方式实现，包括但不限于：\n\n1. **个性化学习**：通过与学生的直接交流和讨论，了解他们的兴趣和需求，从而提供个性化的学习体验。\n2. **实践与项目**：参与或组织实际的项目或研究，通过实践来深化理解，增强学生的实践能力和解决问题的能力。\n3. **学术诚信**：确保所有提交的论文、报告等材料都经过严格的质量检查和校对，以体现学术诚信和严谨性。\n4. **职业发展**：提供职业指导、实习机会、职业规划指导等，帮助学生在学术界找到自己的位置。\n\n在这样的背景下，参与学术活动、职业发展和个人兴趣的提升，都是提升学位和学术地位的有效途径。":
    "</think> The “bachelor’s degree confirmed as award-winning can be waived and then go for reallocation” you mention may refer to how far, in research or teaching, a student’s interest and ability to learn in a particular field (such as research, teaching or project management) is recognised. This recognition may come from the student’s interest and enthusiasm in a particular field, and from expectations for their future career. In academic research and teaching, recognition of students is usually achieved in several ways, including but not limited to: 1. **Personalised learning**: through direct exchange and discussion with students, understand their interests and needs, and so offer a personalised learning experience. 2. **Practice and projects**: take part in or organise real projects or research, deepening understanding through practice and strengthening students’ practical and problem-solving abilities. 3. **Academic integrity**: make sure all submitted papers, reports and other materials pass strict quality checks and proofreading, to reflect academic integrity and rigour. 4. **Career development**: offer career guidance, internships and career planning, helping students find their place in academia. Against this background, taking part in academic activities, career development and the raising of personal interests are all effective ways to raise one’s degree and academic standing.",
  "</think>\n\n在这次对话中，Tom展示了他在人工智能领域的研究与合作，强调了技术与伦理的平衡。两人不仅深入探讨了各自领域的共同点与挑战，也展现了在跨领域的合作与共融。这场跨领域的交流既展现了智慧与深化。":
    "</think> In this conversation, Tom presented his research and cooperation in the field of artificial intelligence and stressed the balance between technology and ethics. The two not only explored in depth the common ground and the challenges of their fields, but also showed cooperation and blending across fields. This exchange across fields both showed wisdom and deepening.",
  "好的，需要确保不超过300字内精炼有深度，控制精炼有平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡平衡。确保既既既既既既既既既与与。确保既既既既既既既既与。确保既既既既既既既与。确保既既既既既既既既与。确保既既既既既既。确保既既既既。\n</think>。精炼既既与。深化共融。":
    "All right, it has to be concise and deep within 300 characters, keep it concise and with balance [the word “balance” 41 times in a row]. Make sure both [nine times] and and. Make sure both [eight times] and. [Four more sentences of the same kind, the last two without the “and”.] </think>. Concise both both and. Deepen the blending.",
  "</think>\n\n### 1. **平衡技术与伦理**\n随着AI和机器学习的融合，越来越多的公司开始将AI和机器学习结合起来。但同时也面临着数据隐私、算法偏见、社会影响等问题。如何平衡技术与伦理，确保AI的应用既创新又符合人类利益，是未来发展的重要考量。\n\n### 2. **动态变化与学习**\n随着AI和机器学习的快速发展，数据和算法的复杂性也在不断变化。如何在保持AI和机器学习模型能力的同时，适应新的环境，是新兴领域的一个重要课题。\n\n这一过程需要动态的适应，既要掌握技术，又要在真实世界中建立新的关系。通过不断学习，AI技术会更好地融入人类社会，真正实现真正的价值。\n\n这一过程不仅考验了技术的深度，也让人们看到了技术与人文关怀的结合，展现出无限的潜力。未来，两者将携手合作，共同推动机器学习领域的发展，让技术真正走向更加真实、公正和有益。\n\n这一过程不仅展示了技术与人文关怀的结合，也展现了跨领域合作的新兴领域，展示了技术发展对":
    "</think> ### 1. **Balancing technology and ethics** As AI and machine learning merge, more and more companies are beginning to combine AI and machine learning. But they also face problems such as data privacy, algorithmic bias and social impact. How to balance technology and ethics, so that the use of AI is both innovative and in line with human interests, is an important consideration for future development. ### 2. **Dynamic change and learning** With the rapid development of AI and machine learning, the complexity of data and algorithms keeps changing too. How to adapt to new environments while keeping the abilities of AI and machine learning models is an important topic in emerging fields. This process needs dynamic adaptation: mastering the technology and also building new relationships in the real world. Through continual learning, AI technology will blend better into human society and truly realise true value. This process not only tests the depth of the technology, it also lets people see technology combined with humanistic care, showing unlimited potential. In future the two will work hand in hand to advance the field of machine learning together, so that technology truly becomes more real, fair and beneficial. This process not only shows technology combined with humanistic care, it also shows the emerging field of cooperation across fields, and shows what the development of technology",
  "</think>\n\n### 1. **平衡技术与伦理**\n随着人工智能和机器学习技术的快速发展，AI和机器学习正在快速发展。如何确保AI系统的安全性、公平性、透明性，以及对人类进行适当的干预，是一个值得深思的话题。\n\n### 2. **动态变化与真实**\n随着AI和机器学习技术的快速发展，AI和机器学习系统会经历从“静态”到“动态”的转变。动态环境下的AI系统更加真实，AI在决策和行为上也更加动态，能够根据实时变化进行调整，既保持了人类的主导地位，又对AI进行了不可或缺的监督和控制。\n\n### 3. **教育与人才培养**\n教育不仅仅是知识的传递，更是人才培养的起点。AI和机器学习的结合将不仅仅是技术上的挑战，而是人才的培养方向，需要在知识、伦理、情感等方面得到充分考虑。\n\n这一过程不仅推动了教育体系的完善，也培养了人类的全面发展，确保知识和技术的传承与应用。教育不仅仅是传授知识，更深层次地影响着个体的发展，形成人与技术的和谐共":
    "</think> ### 1. **Balancing technology and ethics** With the rapid development of artificial intelligence and machine learning, AI and machine learning are developing rapidly. How to ensure the safety, fairness and transparency of AI systems, and appropriate intervention on humans, is a topic worth thinking about deeply. ### 2. **Dynamic change and the real** With the rapid development of AI and machine learning, AI and machine learning systems will go through a shift from “static” to “dynamic”. AI systems in a dynamic environment are more real, and AI is also more dynamic in its decisions and behaviour, able to adjust to changes in real time, which keeps humans in the leading position and also puts AI under indispensable supervision and control. ### 3. **Education and the training of talent** Education is not only the passing on of knowledge, it is the starting point for training talent. The combination of AI and machine learning will not only be a technical challenge but a direction for training talent, which needs full consideration in knowledge, ethics, emotion and other respects. This process not only advances the education system, it also fosters the all-round development of humans and ensures that knowledge and technology are handed down and applied. Education is not only the teaching of knowledge; at a deeper level it shapes the development of the individual, forming a harmony between people and technology",
  "好的，用户问他们讨论在机器学习领域，需要提供具体的见解。首先，我需要确认用户的具体需求。他们可能是在准备一个项目报告，或者是在寻找一个有效的策略来提升销售业绩。\n\n用户可能希望得到一个清晰的结构，包括对机器学习的一些基本观点，比如数据质量、算法的准确性，以及未来的发展方向。同时，用户可能希望看到不同的技术如何协作，比如使用神经网络或其他机器学习方法。\n\n接下来，我需要考虑用户的具体需求，比如他们可能想知道他们对机器学习的实际经验，或者希望得到一个清晰的切实可行的计划。同时，还要考虑到项目的时间线，包括是否需要跟上技术团队或者相关政府机构的要求。\n</think>\n\n在机器学习领域，机器学习技术的实现需围绕数据质量、算法的准确性、效率以及市场需求展开。以下是为此设计的见解：\n\n1. **数据质量**：机器学习算法应通过数据清洗、整合、去重等环节，确保数据准确性和一致性。\n2. **算法效率**：算法应优化，避免复杂性，提高计算效率":
    "All right, the user asks about their discussion in the field of machine learning, and specific insights need to be given. First, I need to confirm what exactly the user needs. They may be preparing a project report, or looking for an effective strategy to raise sales. The user may want a clear structure, including some basic points about machine learning, such as the quality of data, the accuracy of algorithms, and where the field is going. The user may also want to see how different techniques work together, such as using neural networks or other machine learning methods. Next, I need to consider the user’s specific needs: they may want to know their practical experience of machine learning, or want a clear and workable plan. The timeline of the project has to be considered too, including whether the requirements of the technical team or of the government bodies concerned have to be kept up with. </think> In the field of machine learning, putting the technology into practice has to centre on the quality of data, the accuracy and efficiency of algorithms, and what the market needs. Here are insights designed for that: 1. **Data quality**: machine learning algorithms should make sure, through cleaning, merging and de-duplicating the data, that the data is accurate and consistent. 2. **Algorithm efficiency**: algorithms should be optimised, avoiding complexity and raising computing efficiency",
  "嗯，用户的问题是关于被授予学士学位，该是否还想加在系子上？问，谢意或者安其已确认获奖学士学位是否可免除然后在系子上。首先，我需要确认学士学位的具体要求。记得学士学位包括硕士学位、科士学位和科研经理，所以用户可能需要了解具体的指导。然后，要检查用户的使用场景，比如他们可能需要的是在学术论文中开头的引入，或者是在申请某个课程上的入门。\n\n可能需要提醒用户，学士学位可能涉及学科的交叉点，因此建议他们查阅相关资料或参加学术会议。同时，要确保回答准确，同时保持简洁。\n</think>\n\n学士学位通常由硕士学位之外，具体规定如下：\n\n1. **学位内容**：学士学位的学术目标（如硕士学位）决定了学生的学术兴趣和学术目标。\n2. **学位范围**：学士学位的学术范围从硕士学位、科研经理到学术期刊等，确保学生有充分的学术基础。\n3. **学术规范**：学士学位的学术活动应遵循学术规范，如引入研究方法、论文格式等。\n\n因此，学士学位应明确标注其学":
    "Hmm, the user’s question is about being awarded a bachelor’s degree, and whether one still wants to add it on the department? It asks, thanks or whether An Qi’s bachelor’s degree, already confirmed as award-winning, can be waived and then on the department. First, I need to confirm the specific requirements of a bachelor’s degree. I remember that a bachelor’s degree includes a master’s degree, a “science” degree and a research manager, so the user may need specific guidance. Then, check the user’s situation: what they need may be the introduction at the start of an academic paper, or a way into applying for some course. The user may need reminding that a bachelor’s degree can involve points where disciplines cross, so I suggest they look up the relevant material or attend academic conferences. Also, make sure the answer is accurate and keep it brief. </think> A bachelor’s degree is usually apart from the master’s degree, and the specific rules are as follows: 1. **Content of the degree**: the academic aim of a bachelor’s degree (such as a master’s degree) decides the student’s academic interests and aims. 2. **Scope of the degree**: the academic scope of a bachelor’s degree runs from the master’s degree and the research manager to academic journals, making sure students have a full academic grounding. 3. **Academic norms**: the academic activities of a bachelor’s degree should follow academic norms, such as introducing research methods and the format of papers. So a bachelor’s degree should clearly mark its academic",
};
/** Texts longer than this many characters are cut for display, and say so. */
export const SHOWN = 420;
const shownText = (text: string) => text.replace(/�/g, '').trim().slice(0, SHOWN);
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;

function Text({ text, ended }: { text: string; ended: boolean }) {
  const all = text.replace(/�/g, '').trim();
  const cut = all.length > SHOWN;
  const marks = text.length - text.replace(/�/g, '').length;
  const breaks = text.length - text.replace(/\n/g, '').length;
  return (
    <>
      {all.slice(0, SHOWN).replace(/\n/g, ' ↵ ') || (marks ? `(no printable text: the mark � ${marks.toLocaleString('en')} times)` : breaks ? `(no printable text: ${breaks.toLocaleString('en')} line breaks)` : '(nothing)')}
      {cut ? <span className="replies__cut"> (the remaining {(all.length - SHOWN).toLocaleString('en')} characters are not shown)</span> : !ended && <span className="replies__cut"> (cut by the length limit)</span>}
      {englishFor(text) && <span className="unit__english">{englishFor(text)}</span>}
    </>
  );
}

const Question = ({ text, thinking }: { text: string; thinking: boolean }) => (
  <h4>
    {text.replace(/\n/g, ' ↵ ')}{englishFor(text) && <> ({englishFor(text)})</>}
    <span className="replies__cut">{thinking ? ' · prompt ends with an opened thinking tag' : ' · no thinking tag in the prompt'}</span>
  </h4>
);

/** The best and the worst of one group of completions, with the terms of each one's reward. */
export function ScoredGroup({ example }: { example: Example }) {
  return (
    <div className="replies__group">
      <Question text={example.question} thinking={example.thinking_opened} />
      {example.completions.map((c, i) => (
        <p key={i}>
          <span className="replies__cut">
            {i === 0 ? 'Highest reward of its group' : 'Lowest reward of its group'}, {signed(c.total)}: length {signed(c.length)}
            {c.closed_its_thinking ? <>, thinking length {signed(c.thinking_length)}, closing tag {signed(c.one_closing_tag)}</> : ', no closing thinking tag'}
            , repetition {signed(c.repetition)}, reward model {signed(c.reward_model)}. {c.characters.toLocaleString('en')} characters, {c.tokens.toLocaleString('en')} tokens:{' '}
          </span>
          <Text text={c.text} ended={c.ended} />
        </p>
      ))}
    </div>
  );
}

/** What several sets of weights wrote for the same prompts: the first completion each one sampled. */
export function Writers({ writers }: { writers: { label: string; samples: Sample[] }[] }) {
  const questions = writers[0]?.samples ?? [];
  return (
    <div className="replies">
      {questions.slice(0, 2).map((q, i) => (
        <div className="replies__group" key={q.question}>
          <Question text={q.question} thinking={q.thinking_opened} />
          {writers.filter(w => w.samples[i]).map(w => (
            <p key={w.label}>
              <span className="replies__cut">{w.label}, reward {signed(w.samples[i].reward)}, {w.samples[i].tokens.toLocaleString('en')} tokens: </span>
              <Text text={w.samples[i].text} ended={w.samples[i].ended} />
            </p>
          ))}
        </div>
      ))}
    </div>
  );
}

/** The sets of weights whose samples the lesson prints, by their name in the result. */
export const PRINTED = ['the released GRPO weights', 'the released PPO weights', 'local_grpo_rate_x50', 'local_ppo_rate_x50'];

// A displayed text in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'policy_gradients.json',
  problems: data => {
    const d = data as { examples: Example[]; start_scored_again: { samples: Sample[] } | null; models: { name: string; samples?: Sample[] }[] };
    const printed = [...(d.start_scored_again?.samples ?? []).slice(0, 2), ...d.models.filter(m => PRINTED.includes(m.name)).flatMap(m => (m.samples ?? []).slice(0, 2))];
    const texts = [...d.examples.flatMap(e => [e.question, ...e.completions.map(c => c.text)]), ...printed.flatMap(s => [s.question, s.text])].map(shownText);
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the text: ${t.slice(0, 40)}`);
  },
});
