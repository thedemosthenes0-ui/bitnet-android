"""Plays the user in realistic conversations with BitNet, in the exact format of the app.

A conversation is a list of turns; more(reply) returns the turns that follow a reply (a follow-up question, a quiz answer,
a tool result) or None. Everything BitNet says is written by BitNet itself."""
import json, random, re
EOT = 128009
DATES = ["Friday, 1 January 2027", "Monday, 8 February 2027", "Wednesday, 17 March 2027", "Sunday, 6 June 2027"]
SYS = "You are BitNet, a helpful assistant on the user's phone. Today is {}. Give clear, correct and concise answers."
TOOLS = ('\nYou have live web access through tools. To use one, reply with only the call:\n<tool name="web_search">{"query": "..."}</tool> for news, prices, weather, sports, products and anything after 2023\n'
         '<tool name="run_code">{"code": "print(...)"}</tool> to calculate with JavaScript\nOtherwise answer directly.')
EX = [("User", "bitcoin price"), ("Assistant", '<tool name="web_search">{"query": "bitcoin price today"}</tool>'), ("Tool", "1. Bitcoin price\nhttps://coin.example\nBTC 61,240 USD"),
      ("Assistant", "Bitcoin is at about 61,240 US dollars."), ("User", "python one-liner to reverse a string s"), ("Assistant", "```python\ns[::-1]\n```"), ("User", "quiz me on planets"), ("Assistant", "Which planet is the largest?\nA) Mars\nB) Jupiter\nC) Venus\nD) Earth"), ("User", "873*49"),
      ("Assistant", '<tool name="run_code">{"code": "print(873*49)"}</tool>'), ("Tool", "42777"), ("Assistant", "873 × 49 = 42,777")]
CALL = re.compile(r'<tool name="(\w+)">(.*?)(</tool>|$)', re.S)
OFFLINE = ["error: search failed, no internet connection", "error: search failed, the site did not answer in time"]
TOPICS = """photosynthesis|cellular respiration|mitosis and meiosis|osmosis|enzymes|DNA replication|protein synthesis|natural selection|the nervous system|the heart|the immune system|hormones|homeostasis|ecosystems and food webs|the nitrogen cycle|genetic inheritance|ionic and covalent bonding|the periodic table|moles and molar mass|acids and bases|redox reactions|electrolysis|rates of reaction|chemical equilibrium|Le Chatelier's principle|organic chemistry functional groups|isotopes|energetics|Newton's laws|momentum|kinetic and potential energy|electric circuits|Ohm's law|magnetism|electromagnetic induction|waves|refraction|the Doppler effect|radioactivity|nuclear fission and fusion|special relativity|black holes|quantum tunnelling|entropy|specific heat capacity|projectile motion|circular motion|gravity|quadratic equations|completing the square|simultaneous equations|trigonometry|the unit circle|logarithms|exponential growth|derivatives|the chain rule|integration|limits|vectors|matrices|probability|conditional probability|the normal distribution|standard deviation|hypothesis testing|sequences and series|complex numbers|proof by induction|circle theorems|percentages|fractions|supply and demand|price elasticity|inflation|GDP|fiscal policy|monetary policy|market failure|externalities|comparative advantage|monopoly|opportunity cost|marketing mix|cash flow|break-even analysis|SWOT analysis|World War 1 causes|the Treaty of Versailles|the rise of Hitler|World War 2|the Cold War|the Cuban missile crisis|the Russian Revolution|the French Revolution|the Industrial Revolution|apartheid|the civil rights movement|the Ottoman Empire|ancient Rome|ancient Egypt|the Silk Road|decolonisation|the United Nations|plate tectonics|volcanoes|earthquakes|climate change|the water cycle|rivers and erosion|urbanisation|population pyramids|globalisation|deforestation|renewable energy|metaphor and simile|essay structure|how to write a thesis statement|persuasive writing|Macbeth|Romeo and Juliet|An Inspector Calls|Of Mice and Men|1984|The Great Gatsby|Lord of the Flies|poetry analysis|active and passive voice|commas and semicolons|binary numbers|how the internet works|TCP/IP|encryption|recursion|sorting algorithms|big O notation|object-oriented programming|databases and SQL|machine learning|neural networks|operating systems|CPU architecture|logic gates|classical conditioning|memory models|cognitive biases|Maslow's hierarchy|attachment theory|research methods|utilitarianism|Kant's ethics|Plato's cave|democracy|separation of powers|human rights|Islam|Buddhism|Christianity|the theory of knowledge|Spanish past tense|French verbs|Arabic greetings|nutrition|sleep|muscle growth|first aid for burns|budgeting|compound interest|how credit cards work|taxes|stoicism|time management""".split('|')
EXPLAIN = ["Explain {}", "explain {} simply", "what is {}?", "can you explain {} like I'm 12", "I don't understand {}. Help", "Explain {} step by step with an example", "give me a summary of {}", "key points about {} for my exam", "Make revision notes on {}", "how does {} work",
           "Why is {} important?", "what are common mistakes students make with {}", "give me an analogy for {}", "Teach me {} from scratch", "tl;dr {}", "{} in 3 bullet points", "Make flashcards for {}", "how would I answer an exam question on {}? Give a model answer", "mnemonic for {}", "what should I know about {} before my test tomorrow"]
QUIZ = ["Quiz me on {}", "quiz me on {}, one question at a time", "test me on {}", "Give me 5 questions about {}", "Ask me a hard question about {}", "multiple choice quiz on {} please", "I have a test on {}. Ask me questions and mark my answers", "Give me 3 exam style questions on {} with answers", "true or false questions about {}", "make a practice test on {}"]
ANS = ["A", "B", "C", "D", "b", "I think it's B", "is it C?", "I don't know", "no idea, tell me", "give me a hint", "True", "false", "skip", "Next question", "next", "harder", "easier please", "Was I right?", "what's the answer?", "Explain why", "ok another one", "mark my answer: it increases", "because of the energy", "1. A 2. C 3. B"]
STUDYNEXT = ["simpler please", "I still don't get it", "give me an example", "why?", "can you give a real life example", "Summarise that in one sentence", "quiz me on this", "what about the exceptions?", "ok and how is this tested in exams", "explain the second point more", "shorter", "make it a table", "What's the difference between that and the opposite?", "how do I remember this", "ok thanks", "give me a practice question"]
CHATNEXT = ["thanks", "make it shorter", "make it more formal", "more casual please", "another one", "why?", "can you expand on that", "give me 3 alternatives", "are you sure?", "now as bullet points", "translate that to Spanish", "nice, continue"]
DAILY = ["hello", "hi", "hey, how are you", "what can you do?", "who made you?", "Write a text to my friend saying I'll be {n} minutes late", "Write an email to my teacher asking for an extension on my {t} essay", "give me {n} ideas for a birthday gift for my dad", "Plan a {n} day study schedule for {t}", "what should I cook with eggs, rice and tomatoes?",
         "Write a short story about a lost robot", "how do I tie a tie", "how do I fall asleep faster", "I'm stressed about exams", "translate 'where is the nearest station?' to French", "Translate to Spanish: I would like a table for {n}", "convert {n} miles to km", "Packing list for {n} days in the mountains", "my phone battery drains fast, what can I do offline", "how to treat a small cut",
         "Write a python function that returns the {n} largest numbers in a list", "what does a segfault mean", "regex for an email address", "fix this: for i in range(10) print(i)", "difference between let and var in javascript", "write a linkedin bio for a student interested in {t}", "motivate me to study {t}", "pros and cons of {t}", "roleplay as an interviewer and ask me about {t}", "how do you say thank you in Japanese",
         "tell me a joke", "Write a poem about {t}", "what's a good opening line for an essay on {t}", "give me a debate argument for and against {t}", "what does 'ubiquitous' mean? use it in a sentence", "rewrite this to sound better: me and him went to the shop because we was hungry"]

def arithmetic(r):
    a, b, c = r.randint(2, 9999), r.randint(2, 999), r.randint(2, 99)
    return r.choice([f"{a}*{b}", f"what is {a} x {b}", f"{a}/{c}", f"{a} + {b} * {c}", f"{c}% of {a}", f"what's {c} percent of {a}?", f"{c}^{r.randint(2, 5)}", f"square root of {a}", f"({a}-{b})/{c}", f"If I save {b} dollars a week, how much is it after {c} weeks?",
                     f"A shirt costs {b} dollars and is {c}% off. What do I pay?", f"average of {a}, {b} and {c}", f"how many seconds are in {c} days", f"{a} divided by {b}, 2 decimals", f"compound interest on {a} at {r.randint(1, 12)}% for {r.randint(2, 20)} years"])

def js(code):
    """The result of simple print(...) calls, as the app's JavaScript would show it."""
    out = []
    for e in re.findall(r'print\((.*?)\)\s*(?:;|$|\n)', code + '\n', re.S) or []:
        e = re.sub(r'\bMath\.', '', e).replace('^', '**'); e = re.sub(r'\.toFixed\(\d\)', '', e)
        if not re.fullmatch(r'[\d\s+\-*/().,%]*((sqrt|pow|round|floor|abs)[\d\s+\-*/().,%]*)*', e) or len(e) > 80 or e.count('**') > 1 or re.search(r'\*\*\s*[(\s+-]*\d{3}', e): return None
        try:
            v = eval(e, {'__builtins__': {}}, {'sqrt': lambda x: x ** .5, 'pow': lambda a, b: a ** b if abs(b) < 40 else 0, 'round': lambda x: int((x + .5) // 1), 'floor': lambda x: int(x // 1), 'abs': abs})
            if type(v) not in (int, float): return None  # BitNet also writes print(...) or print(1, 2)
            out.append(str(int(v)) if float(v).is_integer() and abs(v) < 1e21 else repr(float(v)))
        except Exception: return None
    return '\n'.join(out) or None

def results(row, r):
    p = row['passages']; L = []
    for i in r.sample(range(len(p['url'])), min(4, len(p['url']))):
        t = p['passage_text'][i]; L.append(f"{len(L) + 1}. {t[:r.randint(25, 60)].rsplit(' ', 1)[0]}\n{p['url'][i][:90]}\n{t[:r.randint(120, 240)]}")
    return '\n'.join(L)

class Conv:
    def __init__(s, cat, r, D):
        s.cat, s.r, s.n, s.row = cat, r, 0, None; t = r.choice(TOPICS) if r.random() < .6 or not D['topic'] else r.choice(D['topic']); tools = r.random() < .75; U = lambda x: ("User", x)
        s.rounds = r.choice([1, 2, 2, 3, 4]); s.turns = []
        if cat == 'explain': q = [U(r.choice(EXPLAIN).format(t))]; s.rounds = r.choice([1, 1, 2, 3])
        elif cat == 'quiz':
            q = [U(r.choice(QUIZ).format(t))]; s.rounds = r.choice([2, 3, 4, 5])
            if r.random() < .3 and D['mmlu']: m = r.choice(D['mmlu']); q = [U(r.choice(["", "help with this question: ", "Answer and explain why:\n"]) + m['question'] + '\n' + '\n'.join(f"{'ABCD'[i]}) {c}" for i, c in enumerate(m['choices'])))]; s.rounds = r.choice([1, 2])
        elif cat == 'homework': q = [U(r.choice(["", "", "Solve: ", "help me with my homework: "]) + r.choice(D['math'] if r.random() < .6 else D['sci']))]; s.rounds = r.choice([1, 1, 2])
        elif cat == 'search':
            tools = True; s.row = r.choice(D['marco']); w = s.row['query'].strip()
            q = [U(r.choice(["{}", "{}", "search for {}", "look up {}", "latest on {}", "{}?"]).format(w))]
            if r.random() < .7: q += [("Assistant", '<tool name="web_search">' + json.dumps({"query": w}, ensure_ascii=False) + '</tool>'), ("Tool", r.choice(OFFLINE) if r.random() < .2 else results(s.row, r))]; s.row = None  # the app searches clear cases itself
        elif cat == 'calc': tools = True; q = [U(arithmetic(r))]; s.rounds = 2
        elif cat == 'text':
            c = r.choice(D['ctx'])[:r.randint(500, 1800)]
            if r.random() < .4: tools = True; u = f"https://{r.choice(['en.wikipedia.org/wiki/', 'www.bbc.co.uk/news/', 'www.britannica.com/topic/'])}{t.replace(' ', '_')}"; q = [U(r.choice(["Summarise {}", "{} tldr", "what does {} say?"]).format(u)), ("Assistant", '<tool name="web_fetch">' + json.dumps({"url": u}) + '</tool>'), ("Tool", r.choice(["error: could not open " + u + ", no internet connection"]) if r.random() < .15 else f"# {t}\nURL: {u}\n\n{c}")]
            else: q = [U(r.choice(["Summarise this:\n{}", "{}\n\nsummarise in 3 bullet points", "Explain this text simply: {}", "Make 5 quiz questions from this text:\n{}", "{}\n\nWhat is the main idea?", "Rewrite this in simpler words: {}", "Turn these into revision notes:\n{}"]).replace('{}', c))]
        elif cat == 'daily': q = [U(r.choice(DAILY).format(n=r.randint(2, 15), t=t))]
        else: q = [U(r.choice(D['human'])[:1000])]
        s.turns = [("System", SYS.format(r.choice(DATES)) + (TOOLS if tools else ''))] + (EX if tools else []) + q; s.tools = tools
        s.temp = r.choice([0., 0., .6, .6, .6, .9])
    def more(s, reply):
        s.n += 1; m = CALL.search(reply)
        if m:
            if s.n > 5 or not s.tools: return None
            if m[1] == 'run_code':
                try: c = json.loads(m[2])['code']
                except Exception: c = m[2]
                v = js(str(c)); return [("Tool", v)] if v else None
            if m[1] == 'web_search':
                if s.row: v = results(s.row, s.r); s.row = None; return [("Tool", v)]
                return [("Tool", s.r.choice(OFFLINE))]
            return None
        if s.n >= s.rounds: return None
        p = {'quiz': ANS, 'explain': STUDYNEXT, 'homework': STUDYNEXT, 'text': STUDYNEXT}.get(s.cat, CHATNEXT); return [("User", s.r.choice(p))]

CATS = dict(explain=22, quiz=18, homework=12, search=14, calc=7, text=8, daily=10, human=9)
def load():
    from datasets import load_dataset
    D = {}; g = lambda n, c, sp, k: load_dataset(n, c, split=sp).shuffle(seed=3).select(range(k))
    D['marco'] = [x for x in g('microsoft/ms_marco', 'v1.1', 'train', 40000)]; D['mmlu'] = [x for x in g('cais/mmlu', 'all', 'test', 14000) if len(x['question']) < 600]
    D['math'] = [x['question'] for x in g('openai/gsm8k', 'main', 'train', 7400)]; sq = list(g('allenai/sciq', None, 'train', 11000)); D['sci'] = [x['question'] for x in sq]
    D['topic'] = [x['correct_answer'] for x in sq]; D['ctx'] = [x['context'] for x in g('rajpurkar/squad', None, 'train', 20000)] + [x['support'] for x in sq if len(x['support']) > 400]
    h = [x['prompt'] for x in g('HuggingFaceH4/no_robots', None, 'train', 9000)]; h += [x['text'] for x in load_dataset('OpenAssistant/oasst1', split='train') if x['role'] == 'prompter' and x['lang'] == 'en' and x['parent_id'] is None]; D['human'] = h
    print({k: len(v) for k, v in D.items()}, flush=True); return D
def split(D, held):
    """The exams use source questions that the training text never sees."""
    return {k: [x for i, x in enumerate(v) if (i % 20 == 0) == held] for k, v in D.items()}
def encode(tok, turns):
    ids = []
    for a, t in turns: ids += tok.encode(a + ": " + t.strip(), add_special_tokens=False).ids + [EOT]
    return ids + tok.encode("Assistant: ", add_special_tokens=False).ids
