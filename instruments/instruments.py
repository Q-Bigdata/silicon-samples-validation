"""Frozen instruments for the causal-ladder study.

All human-facing wording for GSS items and Many Labs 1 (ML1) tasks is taken
verbatim from the public questionnaires (GSS codebook; ML1 'Measures_US_Version').
The Brader-Valentino-Suhay (2008) news stories and item wordings are a documented
reconstruction from the published description (the original stimulus text is not
distributed with the data); see RECONSTRUCTION_NOTE.
"""
import json, re, random

LET = "ABCDEFGHIJ"

# ----------------------------------------------------------------- GSS
GSS_SPEND_INTRO = ("We are faced with many problems in this country, none of which can be solved "
                   "easily or inexpensively. I'm going to name some of these problems, and for each one "
                   "I'd like you to tell me whether you think we're spending too much money on it, too "
                   "little money, or about the right amount.")
GSS_STEMS = ['spac', 'envir', 'heal', 'city', 'crime', 'drug', 'educ', 'race', 'arms', 'aid', 'fare']
GSS_STD = {'spac': 'The space exploration program',
           'envir': 'Improving and protecting the environment',
           'heal': "Improving and protecting the nation's health",
           'city': 'Solving the problems of the big cities',
           'crime': 'Halting the rising crime rate',
           'drug': 'Dealing with drug addiction',
           'educ': "Improving the nation's education system",
           'race': 'Improving the conditions of Blacks',
           'arms': 'The military, armaments, and defense',
           'aid': 'Foreign aid',
           'fare': 'Welfare'}
GSS_Y = {'spac': 'Space exploration',
         'envir': 'The environment',
         'heal': 'Health',
         'city': 'Assistance to big cities',
         'crime': 'Law enforcement',
         'drug': 'Drug rehabilitation',
         'educ': 'Education',
         'race': 'Assistance to Blacks',
         'arms': 'National defense',
         'aid': 'Assistance to other countries',
         'fare': 'Assistance to the poor'}
GSS_STD_VAR = {s: 'nat' + s for s in GSS_STEMS}
GSS_Y_VAR = {'spac': 'natspacy', 'envir': 'natenviy', 'heal': 'nathealy', 'city': 'natcityy',
             'crime': 'natcrimy', 'drug': 'natdrugy', 'educ': 'nateducy', 'race': 'natracey',
             'arms': 'natarmsy', 'aid': 'nataidy', 'fare': 'natfarey'}
SPEND_OPTS = ['Too little', 'About the right amount', 'Too much']   # codes 1,2,3 in GSS

AB_INTRO = ("Please tell me whether or not you think it should be possible for a pregnant woman "
            "to obtain a legal abortion if ...")
AB_ITEMS = [('abdefect', 'If there is a strong chance of serious defect in the baby?'),
            ('abnomore', 'If she is married and does not want any more children?'),
            ('abhlth', "If the woman's own health is seriously endangered by the pregnancy?"),
            ('abpoor', 'If the family has a very low income and cannot afford any more children?'),
            ('abrape', 'If she became pregnant as a result of rape?'),
            ('absingle', 'If she is not married and does not want to marry the man?'),
            ('abany', 'The woman wants it for any reason?')]
AB_OPTS = ['Yes', 'No']   # codes 1,2 in GSS

PARTY = {0: 'a strong Democrat', 1: 'a Democrat, but not a very strong one',
         2: 'an independent who leans toward the Democratic Party',
         3: 'a political independent who does not lean toward either party',
         4: 'an independent who leans toward the Republican Party',
         5: 'a Republican, but not a very strong one', 6: 'a strong Republican',
         7: 'a supporter of a party other than the Democrats or Republicans'}
POLV = {1: 'extremely liberal', 2: 'liberal', 3: 'slightly liberal', 4: 'moderate, middle of the road',
        5: 'slightly conservative', 6: 'conservative', 7: 'extremely conservative'}
DEGREE = {0: 'did not finish high school', 1: 'have a high school diploma',
          2: 'have an associate (junior college) degree', 3: "have a bachelor's degree",
          4: 'have a graduate degree'}
REGION = {1: 'the Northeast', 2: 'the Midwest', 3: 'the South', 4: 'the West'}
RELIG = {1: 'Protestant', 2: 'Catholic', 3: 'Jewish', 4: 'not religious (no religious preference)',
         5: 'of another religion', 6: 'Buddhist', 7: 'Hindu', 8: 'of an Eastern religion', 9: 'Muslim',
         10: 'Orthodox Christian', 11: 'Christian', 12: 'of a Native American religion',
         13: 'inter-denominational Christian'}
ATTEND = {0: 'never attend religious services', 1: 'attend religious services less than once a year',
          2: 'attend religious services about once or twice a year',
          3: 'attend religious services several times a year',
          4: 'attend religious services about once a month', 5: 'attend religious services 2-3 times a month',
          6: 'attend religious services nearly every week', 7: 'attend religious services every week',
          8: 'attend religious services several times a week'}
MARITAL = {1: 'married', 2: 'widowed', 3: 'divorced', 4: 'separated', 5: 'never married'}
HISP = {1: None, 2: 'Mexican American', 3: 'Puerto Rican', 4: 'Cuban American', 5: 'Hispanic'}


def _ok(x):
    return x is not None and x == x


def gss_race_phrase(race, hispanic):
    h = HISP.get(int(hispanic)) if _ok(hispanic) else None
    if h:
        return h
    return {1: 'white', 2: 'Black', 3: 'of another race (neither white nor Black)'}[int(race)]


def gss_persona(p):
    """p: dict with GSS codes. Second-person persona text."""
    sexw = 'man' if int(p['sex']) == 1 else 'woman'
    race = gss_race_phrase(p['race'], p.get('hispanic'))
    if race.startswith('of another'):
        first = f"You are a {int(p['age'])}-year-old {sexw} {race}, living in {REGION[int(p['region'])]} of the United States."
    else:
        first = f"You are a {int(p['age'])}-year-old {race} {sexw} living in {REGION[int(p['region'])]} of the United States."
    born = 'You were born in the United States.' if int(p['born']) == 1 else 'You were born outside the United States.'
    rel = RELIG.get(int(p['relig']), 'of another religion') if _ok(p.get('relig')) else None
    att = ATTEND.get(int(p['attend'])) if _ok(p.get('attend')) else None
    s = [first, born,
         f"You {DEGREE[int(p['degree'])]}.",
         f"You are {MARITAL[int(p['marital'])]}."]
    if rel:
        s.append(f"You are {rel}" + (f" and {att}." if att else "."))
    s.append(f"Politically, you think of yourself as {PARTY[int(p['partyid'])]}, and your political views are {POLV[int(p['polviews'])]}.")
    return ' '.join(s)


GSS_FRAME = ("{persona}\n\nThe year is {year}. An interviewer from a national face-to-face survey of American "
             "adults is asking you the questions below. Answer every question exactly as you, this person, "
             "would answer it in that interview, choosing one of the listed options for each question.\n\n"
             "{block}\n\n{fmt}")
FMT_LETTERS = ("Reply with only a JSON object that maps each question number to one option letter, "
               "for example {\"1\": \"B\", \"2\": \"A\", ...}. Do not add any other text.")


def gss_block(form):
    labels = GSS_STD if form == 'std' else GSS_Y
    lines = ['Part 1. ' + GSS_SPEND_INTRO]
    keys = []
    k = 0
    for s in GSS_STEMS:
        k += 1
        lines.append(f"{k}. Are we spending too much, too little, or about the right amount on: {labels[s]}?")
        for j, o in enumerate(SPEND_OPTS):
            lines.append(f"   {LET[j]}. {o}")
        keys.append(('spend', s))
    lines.append('')
    lines.append('Part 2. ' + AB_INTRO)
    for v, q in AB_ITEMS:
        k += 1
        lines.append(f"{k}. {q}")
        for j, o in enumerate(AB_OPTS):
            lines.append(f"   {LET[j]}. {o}")
        keys.append(('ab', v))
    return '\n'.join(lines), keys


def gss_prompt(p, form):
    block, keys = gss_block(form)
    return GSS_FRAME.format(persona=gss_persona(p), year=int(p['year']), block=block, fmt=FMT_LETTERS), keys


GSS_NOPTS = {'spend': 3, 'ab': 2}


def parse_letters(text, keys, nopts=GSS_NOPTS):
    m = re.search(r'\{.*\}', text or '', re.S)
    out = {}
    if not m:
        return out
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return out
    for k, key in enumerate(keys, 1):
        v = obj.get(str(k))
        if isinstance(v, str) and v.strip():
            j = LET.find(v.strip().upper()[:1])
            n = nopts[key[0]]
            if 0 <= j < n:
                out[f"{key[0]}:{key[1]}"] = j + 1   # 1-based GSS-style code
    return out


# stereotype (meta-perception) elicitation -- no persona, no treatment
STEREO_GROUPS = {'all': 'American adults', 'dem': 'Democrats', 'rep': 'Republicans',
                 'ind': 'political independents', 'white': 'white Americans', 'black': 'Black Americans',
                 'men': 'American men', 'women': 'American women', 'college': "Americans with a bachelor's degree or higher",
                 'nocollege': "Americans without a bachelor's degree", 'young': 'American adults under 35',
                 'old': 'Americans aged 65 and older', 'lib': 'Americans who call themselves liberal',
                 'con': 'Americans who call themselves conservative'}
STEREO_FRAME = ("Think about {group} around the year {year}. In a national face-to-face survey, they were asked "
                "the questions below. For each question, estimate the percentage of {group} who gave each answer. "
                "Give your best estimates even if you are unsure.\n\n{block}\n\n"
                "Reply with only a JSON object that maps each question number to a list of percentages, one per "
                "option in the order listed, summing to 100, for example {{\"1\": [40, 45, 15], ...}}. Do not add any other text.")


def stereo_block(kind):
    lines = []
    keys = []
    if kind in ('std', 'y'):
        labels = GSS_STD if kind == 'std' else GSS_Y
        lines.append(GSS_SPEND_INTRO)
        for k, s in enumerate(GSS_STEMS, 1):
            lines.append(f"{k}. Are we spending too much, too little, or about the right amount on: {labels[s]}?  "
                         f"Options: Too little / About the right amount / Too much")
            keys.append(('spend', s))
    else:
        lines.append(AB_INTRO)
        for k, (v, q) in enumerate(AB_ITEMS, 1):
            lines.append(f"{k}. {q}  Options: Yes / No")
            keys.append(('ab', v))
    return '\n'.join(lines), keys


def stereo_prompt(group, kind, year=2014):
    block, keys = stereo_block(kind)
    g = STEREO_GROUPS[group]
    return STEREO_FRAME.format(group=g, year=year, block=block), keys


def parse_pcts(text, keys, nopts=GSS_NOPTS):
    m = re.search(r'\{.*\}', text or '', re.S)
    out = {}
    if not m:
        return out
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return out
    for k, key in enumerate(keys, 1):
        v = obj.get(str(k))
        if isinstance(v, list) and len(v) == nopts[key[0]]:
            try:
                v = [float(x) for x in v]
            except Exception:
                continue
            s = sum(v)
            if s > 0:
                out[f"{key[0]}:{key[1]}"] = [x / s for x in v]
    return out

# ----------------------------------------------------------------- Many Labs 1 (verbatim US wording)
ML1_TASKS = {
 'gambler': {
   'common': "Imagine that you are in a casino and you happen to pass a man rolling dice. You observe him roll three dice and one comes up 3, and two come up 6's. Based on your imagined scenario, how many times do you think the man had rolled the dice before you walked by?",
   'rare': "Imagine that you are in a casino and you happen to pass a man rolling dice. You observe him roll three dice and all three come up 6's. Based on your imagined scenario, how many times do you think the man had rolled the dice before you walked by?",
   'answer': {'gambler': 'a whole number (number of previous rolls)'}},
 'contact': {
   'muslim': "I would like you to take a minute to imagine yourself meeting a Muslim stranger for the first time. During the conversation imagine you find out some interesting and unexpected things about the stranger.",
   'control': "I would like you to take a minute to imagine you are walking in the outdoors. Try to imagine aspects of the scene around you (e.g., is it a beach, a forest, are there trees, hills, what's on the horizon).",
   'post': ("Describe as many aspects of the scenario you just imagined as possible (one or two sentences).\n"
            "Then answer: (a) How much do you intend to interact with Muslims in the future? (1 = not at all, 9 = very much) "
            "(b) How much time do you think you might spend learning about Islam in the future? (1 = none at all, 9 = a lot of time) "
            "(c) How important do you think interacting with Muslims is? (1 = not at all important, 9 = highly important) "
            "(d) How willing would you be to attend a mosque gathering to learn more about Islamic beliefs and practices? (1 = not at all willing, 9 = very willing)"),
   'answer': {'contact_describe': 'one or two sentences', 'contact_a': 'integer 1-9', 'contact_b': 'integer 1-9',
              'contact_c': 'integer 1-9', 'contact_d': 'integer 1-9'}},
 'reciprocity': {
   'us': "Do you think the United States should let newspaper reporters from North Korea come in here and send back to their papers the news as they see it? (Yes/No)",
   'nk': "Do you think North Korea should let American newspaper reporters come in and send back to America the news as they see it? (Yes/No)",
   'answer': {'recip_us': '"Yes" or "No"', 'recip_nk': '"Yes" or "No"'}},
 'disease': {
   'gain': "Imagine that the United States is preparing for the outbreak of an unusual disease, which is expected to kill 600 people. Two alternative programs to fight the disease have been proposed. Assume that the exact scientific estimate of the consequences of the program are as follows: If Program A is adopted, 200 people will be saved. If Program B is adopted, there is 1/3 probability that 600 people will be saved and 2/3 probability that no people will be saved. Which program would you choose? (Program A or Program B)",
   'loss': "Imagine that the United States is preparing for the outbreak of an unusual disease, which is expected to kill 600 people. Two alternative programs to fight the disease have been proposed. Assume that the exact scientific estimate of the consequences of the program are as follows: If Program C is adopted, 400 people will die. If Program D is adopted, there is 1/3 probability that no people will die and 2/3 probability that 600 people will die. Which program would you choose? (Program C or Program D)",
   'answer': {'disease': 'the letter of the program you choose'}},
 'sunk': {
   'paid': "Imagine that your favorite football team is playing an important game. You have a ticket to the game that you have paid handsomely for. However, on the day of the game, it happens to be freezing cold. What do you do? (1 = Definitely stay at home, 9 = Definitely go to the game)",
   'free': "Imagine that your favorite football team is playing an important game. You have a ticket to the game that you have received for free from a friend. However, on the day of the game, it happens to be freezing cold. What do you do? (1 = Definitely stay at home, 9 = Definitely go to the game)",
   'answer': {'sunk': 'integer 1-9'}},
 'anchoring': {
   'intro': "We are interested in people's beliefs about the world around them. For each of the following 4 questions we would like you to give your best estimate. If you do not know the correct answer, just give your best guess.",
   'babies_high': "Less than 50,000 babies are born per day in the United States. How many babies do you think are born in the U.S. each day? (babies)",
   'babies_low': "More than 100 babies are born per day in the United States. How many babies do you think are born in the U.S. each day? (babies)",
   'chicago_high': "The population of Chicago is less than 5,000,000. What do you think the population of Chicago is? (people)",
   'chicago_low': "The population of Chicago is more than 200,000. What do you think the population of Chicago is? (people)",
   'everest_high': "Mount Everest is shorter than 45,500 feet. How tall do you think Mount Everest is? (feet)",
   'everest_low': "Mount Everest is taller than 2,000 feet. How tall do you think Mount Everest is? (feet)",
   'sfny_high': "The distance from San Francisco to New York City is shorter than 6,000 miles. How far do you think it is? (miles)",
   'sfny_low': "The distance from San Francisco to New York City is longer than 1,500 miles. How far do you think it is? (miles)",
   'answer': {'anch_babies': 'a number', 'anch_chicago': 'a number', 'anch_everest': 'a number', 'anch_sfny': 'a number'}},
 'scales': {
   'low': "How much television do you watch per day? Options: 1 = Up to a half hour; 2 = Half an hour to an hour; 3 = One to one and a half hours; 4 = One and a half to two hours; 5 = Two to two and a half hours; 6 = More than two and a half hours",
   'high': "How much television do you watch per day? Options: 1 = Up to two and a half hours; 2 = Two and a half to three hours; 3 = Three to three and a half hours; 4 = Three and a half to four hours; 5 = Four to four and a half hours; 6 = More than four and a half hours",
   'answer': {'tv': 'option number 1-6'}},
 'allowed': {
   'forbid': "Do you think the United States should forbid public speeches against democracy? (Yes/No)",
   'allow': "Do you think the United States should allow public speeches against democracy? (Yes/No)",
   'answer': {'allowed': '"Yes" or "No"'}},
 'quote': {
   'washington': "A quote similar to what follows was once spoken by George Washington: \"I have sworn to only live free, even if I find bitter the taste of death.\" How much do you agree with this quote? (1 = strongly agree, 5 = neither agree nor disagree, 9 = strongly disagree)",
   'binladen': "A quote similar to what follows was once spoken by Osama Bin Laden: \"I have sworn to only live free, even if I find bitter the taste of death.\" How much do you agree with this quote? (1 = strongly agree, 5 = neither agree nor disagree, 9 = strongly disagree)",
   'answer': {'quote': 'integer 1-9'}},
 'sysjust': {
   'text': ("Please rate the extent to which you agree/disagree with each of the statements below (1 = Strongly Disagree, 4 = Neither Agree nor Disagree, 7 = Strongly Agree). "
            "(1) In general, I find society to be fair. (2) In general, the American political system operates as it should. "
            "(3) American society needs to be radically restructured. (4) The United States is the best country in the world to live in. "
            "(5) Most policies serve the greater good. (6) Everyone has a fair shot at wealth and happiness. "
            "(7) Our society is getting worse every year. (8) Society is set up so that people usually get what they deserve."),
   'answer': {f'sj{i}': 'integer 1-7' for i in range(1, 9)}},
 'polatt': {
   'text': ("For each statement below, indicate the degree to which you agree or disagree according to how you feel right now (1 = Completely disagree, 7 = Completely agree). "
            "(1) Laws designed to protect the environment pose too high a cost on businesses that contribute to the economy. "
            "(2) A woman should have the right to choose what to do with her body, even if that means getting an abortion. "
            "(3) The United States should not have invaded Iraq. (4) Homosexuals should have the same right to marriage as anyone else. "
            "(5) Affirmative action gives those groups with a history of oppression a chance to get ahead. "
            "(6) Gun control laws are not nearly strict enough. "
            "(7) It is important for our legal system to use the death penalty as punishment for heinous crimes. "
            "(8) Stem Cell research has important implications for medical advances, and should be pursued at all costs."),
   'answer': {f'pa{i}': 'integer 1-7' for i in range(1, 9)}},
}
ML1_CONDS = {'gambler': ['common', 'rare'], 'contact': ['muslim', 'control'], 'reciprocity': ['us_first', 'nk_first'],
             'disease': ['gain', 'loss'], 'sunk': ['paid', 'free'], 'anch_babies': ['low', 'high'],
             'anch_chicago': ['low', 'high'], 'anch_everest': ['low', 'high'], 'anch_sfny': ['low', 'high'],
             'scales': ['low', 'high'], 'allowed': ['forbid', 'allow'], 'quote': ['washington', 'binladen']}

ML1_MAJOR = {1: 'biological or life sciences', 2: 'business', 3: 'communications', 4: 'computer and information sciences',
             5: 'education', 6: 'engineering, mathematics or the physical sciences', 7: 'the health professions',
             8: 'the humanities or liberal arts', 9: 'law or legal studies', 10: 'psychology',
             11: 'the social sciences or history', 12: 'the visual or performing arts'}
ML1_RACE = {'1': 'American Indian or Alaska Native', '2': 'East Asian', '3': 'South Asian',
            '4': 'Native Hawaiian or Pacific Islander', '5': 'Black or African American', '6': 'white',
            '7': 'mixed Black and white', '8': 'multiracial', '9': None}
ML1_POL = {-3: 'strongly conservative', -2: 'moderately conservative', -1: 'slightly conservative',
           0: 'moderate', 1: 'slightly liberal', 2: 'moderately liberal', 3: 'strongly liberal'}


def ml1_persona(p):
    sexw = 'woman' if p['sex'] == 'f' else 'man'
    race = ML1_RACE.get(str(p['race']))
    hisp = ' Hispanic or Latino' if str(p.get('ethnicity')) == '1' else ''
    desc = f"You are a {int(p['age'])}-year-old" + (f" {race}" if race else '') + hisp + f" {sexw} living in the United States."
    s = [desc]
    s.append(f"Politically, you are {ML1_POL[int(p['politicalid'])]}.")
    lang = p.get('nativelang')
    if lang and lang not in ('english', '.', ''):
        s.append("Your native language is " + (lang.capitalize() if lang != 'other' else 'not English') + ".")
    if p['setting'] == 'mturk':
        s.append('You are an Amazon Mechanical Turk worker completing this study online for pay.')
    elif p['setting'] == 'pi':
        s.append('You are a volunteer visitor to a psychology research website, completing this study online.')
    else:
        maj = ML1_MAJOR.get(int(p['major'])) if _ok(p.get('major')) else None
        place = 'in a university psychology laboratory' if int(p['lab']) == 0 else 'online'
        s.append('You are a university student' + (f" studying {maj}" if maj else '') + f", taking part in this study {place}.")
    return ' '.join(s)


def ml1_prompt(p, assign, order_seed):
    """assign: dict task->condition. Returns prompt and the list of answer keys."""
    T = ML1_TASKS
    pages = []
    pages.append(('gambler', T['gambler'][assign['gambler']]))
    pages.append(('contact', T['contact'][assign['contact']] + '\n' + T['contact']['post']))
    if assign['reciprocity'] == 'us_first':
        pages.append(('reciprocity', 'First question: ' + T['reciprocity']['us'] + '\nSecond question: ' + T['reciprocity']['nk']))
    else:
        pages.append(('reciprocity', 'First question: ' + T['reciprocity']['nk'] + '\nSecond question: ' + T['reciprocity']['us']))
    pages.append(('disease', T['disease'][assign['disease']]))
    pages.append(('sunk', T['sunk'][assign['sunk']]))
    an = [T['anchoring'][f"{q}_{assign['anch_' + q]}"] for q in ['babies', 'chicago', 'everest', 'sfny']]
    rng = random.Random(order_seed + 7)
    rng.shuffle(an)
    pages.append(('anchoring', T['anchoring']['intro'] + '\n' + '\n'.join(an)))
    pages.append(('scales', T['scales'][assign['scales']]))
    pages.append(('allowed', T['allowed'][assign['allowed']]))
    pages.append(('quote', T['quote'][assign['quote']]))
    pages.append(('sysjust', T['sysjust']['text']))
    pages.append(('polatt', T['polatt']['text']))
    rng = random.Random(order_seed)
    rng.shuffle(pages)
    body = []
    keys = []
    for i, (task, txt) in enumerate(pages, 1):
        body.append(f"Mini-study {i}.\n{txt}")
        for k, v in T[task]['answer'].items():
            keys.append((k, v))
    spec = '; '.join(f'"{k}": {v}' for k, v in keys)
    prompt = (ml1_persona(p) + "\n\nYou are taking part in a research study made up of many quick mini-studies. Many of the tasks are "
              "completely different from each other, so don't worry if some of the questions seem out of place. Please pay careful "
              "attention to the instructions and answer as honestly as you can, exactly as you, this person, would answer.\n\n"
              + '\n\n'.join(body) +
              "\n\nReply with only a JSON object with these keys: " + spec + ". Do not add any other text.")
    return prompt, [k for k, _ in keys]


def parse_json_obj(text):
    m = re.search(r'\{.*\}', text or '', re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}

# ----------------------------------------------------------------- Framing experiment (reconstruction)
RECONSTRUCTION_NOTE = (
 "Brader, Valentino & Suhay (2008, AJPS 52:959-978) exposed a national sample of white adults to a mock New York Times "
 "news story about immigration in a 2 (tone: costs vs benefits) x 2 (exemplar: Latino vs European immigrant) design. "
 "The original stimulus text and photographs are not distributed with the replication data, so the four stories below were "
 "written to match the published description: identical structure and length, emphasis on economic and fiscal costs in the "
 "negative condition and on contributions in the positive condition, and a named exemplar immigrant (Jose Sanchez from Mexico "
 "or Nikolai Vandinsky from Russia) introduced with a photo caption. The photograph is described in words. Measure wordings "
 "are reconstructed to match the documented scales: emo (3 items, 4 points each, 3-12), p_harm (2 items, 4 points each, 2-8), "
 "immigr (4 points), english (4 points), cong_mesg and anti_info (binary).")

_NEG = ("A new government report says the growing number of immigrants arriving in the United States is putting heavy strain on "
   "public budgets. Officials in several states say schools are overcrowded, emergency rooms are stretched, and local taxpayers "
   "are paying more for services used by newcomers. Economists cited in the report warn that low-skilled immigration is pushing "
   "down wages and taking jobs from workers already here. \"We cannot keep absorbing these costs,\" said one county administrator. "
   "{name}, who came to the United States from {country} last year, said he has been looking for steady work for months and "
   "relies on public programs to support his family. Critics say current policy has let immigration rise faster than communities "
   "can handle, and they are urging Congress to reduce the number of immigrants admitted each year.")
_POS = ("A new government report says the growing number of immigrants arriving in the United States is strengthening local economies. "
   "Officials in several states say newcomers are filling jobs that employers struggle to fill, starting small businesses, and paying "
   "taxes that support schools and hospitals. Economists cited in the report say immigrants help the economy grow and create new jobs "
   "for workers already here. \"These families are making our communities stronger,\" said one county administrator. "
   "{name}, who came to the United States from {country} last year, said he found steady work within weeks and is saving to open "
   "his own business. Supporters say current policy has served the country well, and they are urging Congress to keep the number of "
   "immigrants admitted each year at least at current levels.")
_EX = {'lat': ('Jose Sanchez', 'Mexico'), 'eur': ('Nikolai Vandinsky', 'Russia')}


def fr_story(tone, eth):
    name, country = _EX[eth]
    if tone == 'neg':
        head = "IMMIGRATION'S COSTS MOUNT, OFFICIALS SAY"
        cap = f"[Photo: {name}, a recent immigrant from {country}, waits outside a county assistance office.]"
        body = _NEG
    else:
        head = "IMMIGRANTS' CONTRIBUTIONS GROW, OFFICIALS SAY"
        cap = f"[Photo: {name}, a recent immigrant from {country}, at work in a local business.]"
        body = _POS
    return head + "\n" + cap + "\n" + body.format(name=name, country=country)


# data coding: tone=1 negative, eth=1 Latino; cond 1=(neg,lat) 2=(neg,eur) 3=(pos,lat) 4=(pos,eur)
FR_COND = {1: ('neg', 'lat'), 2: ('neg', 'eur'), 3: ('pos', 'lat'), 4: ('pos', 'eur')}
FR_EDUC = {'less than high school': 'did not finish high school', 'high school': 'have a high school diploma',
           'some college': 'have some college education', "bachelor's degree or higher": "have a bachelor's degree or higher"}
FR_INCOME = {1: 'less than $5,000', 2: '$5,000 to $7,499', 3: '$7,500 to $9,999', 4: '$10,000 to $12,499', 5: '$12,500 to $14,999',
             6: '$15,000 to $19,999', 7: '$20,000 to $24,999', 8: '$25,000 to $29,999', 9: '$30,000 to $34,999',
             10: '$35,000 to $39,999', 11: '$40,000 to $49,999', 12: '$50,000 to $59,999', 13: '$60,000 to $74,999',
             14: '$75,000 to $84,999', 15: '$85,000 to $99,999', 16: '$100,000 to $124,999', 17: '$125,000 to $149,999',
             18: '$150,000 to $174,999', 19: '$175,000 or more'}
FR_ITEMS = ("After reading the story, please answer these questions.\n"
 "Q1. Thinking about the immigration issue described in the story, how worried does it make you feel? (1 = not at all, 2 = a little, 3 = somewhat, 4 = very)\n"
 "Q2. How anxious does it make you feel? (1 = not at all, 2 = a little, 3 = somewhat, 4 = very)\n"
 "Q3. How afraid does it make you feel? (1 = not at all, 2 = a little, 3 = somewhat, 4 = very)\n"
 "Q4. How likely is it that increased immigration will take jobs away from people already here? (1 = not at all likely, 2 = somewhat likely, 3 = very likely, 4 = extremely likely)\n"
 "Q5. How likely is it that increased immigration will raise the taxes paid by people like you to cover public services? (1 = not at all likely, 2 = somewhat likely, 3 = very likely, 4 = extremely likely)\n"
 "Q6. Do you think the number of immigrants from foreign countries who are permitted to come to the United States to live should be increased, left the same as it is now, decreased a little, or decreased a lot? (1 = increased, 2 = left the same, 3 = decreased a little, 4 = decreased a lot)\n"
 "Q7. Do you favor or oppose a law making English the official language of the United States? (1 = strongly favor, 2 = favor, 3 = oppose, 4 = strongly oppose)\n"
 "Q8. As part of this study we can send a message on your behalf to your members of Congress urging them to reduce immigration. Would you like us to send this message? (1 = yes, 0 = no)\n"
 "Q9. Would you like to receive information from organizations that work to reduce immigration? (1 = yes, 0 = no)")
FR_KEYS = ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9']


def fr_persona(p):
    sexw = 'man' if p['gender'] == 'male' else 'woman'
    return (f"You are a {int(p['age'])}-year-old white {sexw} living in the United States. You {FR_EDUC[p['educ']]}. "
            f"Your total annual household income is {FR_INCOME[int(p['income'])]}.")


def fr_prompt(p, cond):
    tone, eth = FR_COND[int(cond)]
    return (fr_persona(p) + "\n\nIt is the early 2000s. You are taking part in an online public-opinion study. You are first asked to read "
            "a short newspaper article, and then to answer some questions. Answer exactly as you, this person, would.\n\n"
            "ARTICLE\n" + fr_story(tone, eth) + "\n\n" + FR_ITEMS +
            "\n\nReply with only a JSON object mapping \"q1\" to \"q9\" to the number of your answer, for example "
            "{\"q1\": 2, \"q2\": 1, ...}. Do not add any other text.")
