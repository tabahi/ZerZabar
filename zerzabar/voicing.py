"""English nouns and verbs spelled alike, told apart by the words next to them, without a model.

`noun_or_verb`: pairs that differ in stress or a vowel (record, subject, project, estimate, separate). It may answer None.
`sense`: words read with s as a noun or adjective and with z as a verb: use, house, close, excuse, abuse. It always answers.

One default is wrong too often here (use is a noun in one sentence, a verb in the next four), and the ending is too
quiet for audio to settle it. The words next to it nearly always do: "to use", "we use" / "the use", "use of". `sense`
reads those. For read, live, lead and the like neighbours are not enough: they are in neither set.
"""

_s = lambda text: frozenset(text.split())
MODALS = _s("""will would can could may might must shall should cannot can't won't wouldn't couldn't shouldn't mustn't
    do does did don't doesn't didn't let lets let's please i'll you'll he'll she'll it'll we'll they'll i'd you'd he'd
    she'd we'd they'd who'll gonna""")
PRONOUNS = _s('i you we they who whom')
OBJECTS = _s('me him them us it myself yourself himself herself itself ourselves themselves')
DETERMINERS = _s("""the a an this these those my your his its our their whose no any some each every another
    such what which both all""")
PREPOSITIONS = _s("""of in for by from with without into on at about against after before through under between
    during than as per like over""")
QUANTITIES = _s("""many several few more most other various different new old two three four five six seven eight nine
    ten multiple numerous certain possible potential common main""")
# an adjective or noun that comes before "use" the noun, without an article to show it
BEFORE_USE = _s("""drug land water energy substance alcohol tobacco cannabis marijuana opioid phone internet fuel public
    industrial social service private common daily everyday personal practical commercial domestic medical military constant continued continual
    regular frequent heavy extensive widespread general good better best great little much full free fair long-term
    term exclusive single double first future present actual immediate further proper improper effective efficient
    excessive increased increasing limited mixed residential recreational human own own's make made makes making""")
ADVERBS = _s('not never always often also still just only ever even later soon sometimes usually really actually now then to-day')
SHUTTING = _s('door doors eyes shop shops store stores bank banks poll polls gate gates school schools market markets')
WORDS = _s('use uses house houses close excuse excuses abuse abuses misuse misuses reuse')


def sense(words, i):
    """'noun' (s) or 'verb' (z) for words[i], one of WORDS; '' among `words` is a pause."""
    w = [x.lower().replace('’', "'") for x in words]
    word = w[i]
    at = lambda k: w[k] if 0 <= k < len(w) else ''
    nxt, nxt2 = at(i + 1), at(i + 2)
    j = i - 1                                      # the word before, adverbs skipped: "to really use"
    while at(j) in ADVERBS or (at(j).endswith('ly') and at(j) not in ('only', 'family', 'early', 'daily')):
        j -= 1
    prev, prev2 = at(j), at(j - 1)
    object_next = nxt in OBJECTS or nxt in DETERMINERS or nxt == 'her' or nxt[:1].isdigit()
    noun_before = (prev in DETERMINERS or prev == 'her' or prev in PREPOSITIONS or prev.endswith(("'s", "s'")))
    verb_before = prev in MODALS or prev in PRONOUNS or prev == 'to'

    if word == 'close':
        if prev in ('the', 'a') and prev2 in ('at', 'by', 'to', 'before', 'until', 'since', 'after', 'towards', 'near') \
                and nxt in ('', 'of', 'on'):
            return 'verb'                          # "at the close of the day": the noun from the verb
        if prev == 'the' and nxt == 'of' or prev in ('a', 'its', 'their') and prev2 == 'to' \
                and nxt in ('', 'and', 'in', 'on', 'at', 'with', 'after', 'by', 'have', 'when', 'as'):
            return 'verb'
        if nxt == 'to':                            # "close to", unless "will close to the public"
            return 'verb' if prev in MODALS and prev[:2] != 'do' or prev == 'to' else 'noun'
        if at(i - 1) in ('too', 'so', 'as', 'how', 'very'):
            return 'noun'
        if prev in SHUTTING and prev.endswith('s') and nxt != 'by':
            return 'verb'
        if verb_before and nxt not in ('by', 'together', 'behind', 'beside', 'enough'):
            return 'verb'
        return 'verb' if nxt in DETERMINERS | OBJECTS and not noun_before and nxt != 'both' else 'noun'

    if word in ('house', 'houses'):
        if word == 'house':
            if words[i][:1].isupper() and i:       # the House, the White House
                return 'noun'
            return 'verb' if (prev == 'to' and prev2 not in ('house', 'from') or prev in MODALS) and nxt else 'noun'
        opens = nxt == 'more' and nxt2 == 'than' and (at(i + 3)[:1].isdigit() or at(i + 3) in ('a', 'one')) or \
            nxt == 'at' and nxt2 == 'least' or nxt in ('a', 'an', 'the', 'over', 'about', 'some', 'its', 'their', 'one', 'both') or nxt[:1].isdigit()
        return 'verb' if opens and prev and (prev == 'which' or not noun_before) and prev not in QUANTITIES else 'noun'

    if word in ('uses', 'excuses', 'abuses', 'misuses'):
        if prev in ('he', 'she', 'it', 'who'):
            return 'verb'
        if noun_before and prev not in ('which', 'this', 'what') or prev in QUANTITIES or nxt in ('of', 'for', 'and', 'are', 'were', 'have'):
            return 'noun'
        if word == 'uses':
            ends = nxt in ('', 'that', 'which', 'due', 'including', 'in', 'as', 'to', 'or', 'but', 'is')
            return 'noun' if ends or prev in BEFORE_USE and not object_next else 'verb'
        return 'verb' if object_next else 'noun'

    if word == 'use':
        if nxt in ('of', 'case', 'cases') or prev in ('make', 'made', 'makes', 'making'):
            return 'noun'
        if prev == 'to' and any(x in ('put', 'puts', 'putting') for x in w[max(0, j - 4):j]) and not object_next:
            return 'noun'                          # "put it to use"
        if verb_before:
            return 'verb'
        if noun_before and prev not in ('which', 'all', 'both', 'these', 'those'):
            return 'noun'
        if prev in BEFORE_USE and not object_next:
            return 'noun'
        if not nxt:
            return 'noun'
        # "the long and careful use": an article two words back, and nothing used after it
        if (prev2 in DETERMINERS or prev2 in PREPOSITIONS) and not object_next and not prev.endswith('s'):
            return 'noun'
        return 'verb'

    # abuse, excuse, misuse, reuse
    if word == 'excuse' and not prev and nxt == 'you':
        return 'verb'
    if verb_before or nxt in OBJECTS:
        return 'noun' if noun_before else 'verb'
    return 'verb' if object_next and not noun_before and (not prev or prev.endswith('s') or prev in ('and', 'or', 'people')) else 'noun'


BY_EAR = _s('live lives wind winds')                  # noun and verb, but the neighbours say little and the vowel is clear in audio


# -- nouns and verbs told apart by stress or a vowel: record, subject, project, estimate, separate ------------------
BE = _s("is are was were be been being am isn't aren't wasn't weren't it's that's he's she's they're we're you're i'm")
PEOPLE = _s('people men women children police')
ADJECTIVES = _s('''subject separate appropriate subordinate present abstract moderate deliberate elaborate degenerate
    approximate compound''')
TO_A_THING = _s('due prior access according contrary owing addition response relation subject support eye')      # "due to conflict"


def noun_or_verb(words, i):
    """'noun' (or adjective), 'verb', or None when the words around words[i] do not say; '' is a pause."""
    w = [x.lower().replace('’', "'") for x in words]
    at = lambda k: w[k] if 0 <= k < len(w) else ''
    word, nxt = w[i], at(i + 1)
    j = i - 1
    while at(j) in ADVERBS or (at(j).endswith('ly') and at(j) not in ('only', 'family', 'early', 'daily')):
        j -= 1
    prev, prev2 = at(j), at(j - 1)
    third = word.endswith('s') and not word.endswith('ss')                     # "objects": a plural noun, or "it objects"
    thing_next = nxt in OBJECTS or nxt == 'her' or nxt in DETERMINERS and nxt not in ('which', 'what', 'such', 'no')
    several = prev in PEOPLE or len(prev) > 3 and prev.endswith('s') and not prev.endswith(('ss', 'us', 'is', "'s", "s'")) \
        and prev not in QUANTITIES
    if nxt == 'of' or prev == 'that' and (nxt in BE or nxt in MODALS):      # "that progress is slow"
        return 'noun'
    if third:
        if prev in ('he', 'she', 'it', 'who', 'which', 'that'):
            return 'verb'
        if prev in DETERMINERS and prev not in ('this', 'each', 'every', 'another', 'a', 'an') or prev == 'her' or \
                prev in PREPOSITIONS or prev in QUANTITIES or prev in BE or prev[:1].isdigit() or prev.endswith(("'s", "s'")):
            return 'noun'
        if prev and (thing_next and nxt != 'all' or nxt == 'that' and word in ('estimates', 'recalls', 'suspects', 'records')):
            return 'verb'
        return None
    if prev in MODALS or prev in PRONOUNS or prev in ('which', 'help', 'helps', 'helped'):
        return 'verb'
    if prev == 'to':
        return 'noun' if prev2 in TO_A_THING else 'verb'
    if prev in ('both', 'all') and word in ('refuse', 'reject', 'produce', 'combine', 'convert'):
        return 'verb'
    if prev in DETERMINERS or prev == 'her' or prev in PREPOSITIONS or prev in BE or prev.endswith(("'s", "s'")):
        return 'noun'
    if thing_next:
        return 'verb' if not prev or prev in ('and', 'or') or several else None
    if word == 'produce' and prev in ('fresh', 'local', 'organic', 'farm'):
        return 'noun'
    if several and word not in ADJECTIVES and nxt in ('on', 'with', 'to', 'that', 'from'):
        return 'verb'                              # "leaders deliberate on"
    if (prev2 in DETERMINERS or prev2 == 'her' or prev2.endswith("'s")) and not several and j == i - 1:
        return 'noun'                              # "the first record"
    return None
