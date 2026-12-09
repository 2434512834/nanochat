"""Small, offline vocabulary for high-evidence short language fragments."""


ENGLISH_FUNCTION_WORDS = frozenset(
    "a an and are can could did do does for from had has have how i if in is it its may my of on "
    "or our should that the their them there these they this those to was we were what when where "
    "which who why will with would you your".split()
)
ENGLISH_CONTENT_WORDS = frozenset(
    "add analyze answer asks away build call check class clean close compare complete confirm connect "
    "contact continue data day delete different download easy energy example explain file find fix "
    "formula get give good greeting greetings hello help hold information know language later leave learn "
    "list load logs make match message model name need new now open output page performance please "
    "print process read ready repeat reply report request response result return run save search "
    "send show simple start status stop system table test text thing time today training try use "
    "value view wait want way well word work works world write yesterday".split()
)
ENGLISH_WORDS = ENGLISH_FUNCTION_WORDS | ENGLISH_CONTENT_WORDS

# Prefer distinctive words over shared greetings or common function words.
SIGNATURES = {
    "af": "asseblief baie dankie gaan goeiedag goeie môre môres naamlik skryf vandag vriendelik",
    "de": "bitte danke eigentlich geht guten heißen heute ihnen können möchte morgen natürlich wasch",
    "es": "buenas buenos cómo dónde estás gracias hasta hola mañana miércoles nosotros puedes quiero respuesta",
    "fr": "allez aujourd'hui bonjour bonsoir comment donc expliquer grâce merci pourriez souhaitez veuillez vous",
    "nl": "alstublieft begrijpen bibliotheek groente graag hetje liefst moeten nederlandse vanavond volgende weten",
    "pt": "agora amanhã bem começa desculpe então gostaria hoje muito não olá onde obrigado tudo você vocês",
    "so": "barto fadlan iminka inaan mahadsanid nabad rabaa salaam soomaali waxaan wanaagsan",
    "mk": "благодарам вие денес добро здраво како каде љубов може момче одам ќерка",
    "ru": "будешь дела здравствуйте как когда лучше можно пожалуйста привет сегодня спасибо хорошо",
}
SIGNATURES = {code: frozenset(words.split()) for code, words in SIGNATURES.items()}
LATIN_LANGUAGES = frozenset("af ca cs cy da de en es et fi fr hr hu id it lt lv nl no pl pt ro sk sl so sq sv sw tl tr vi".split())
CYRILLIC_LANGUAGES = frozenset(("bg", "mk", "ru", "uk"))
ARABIC_LANGUAGES = frozenset(("ar", "fa", "ur"))
SCRIPT_LANGUAGES = {"latin": LATIN_LANGUAGES, "cyrillic": CYRILLIC_LANGUAGES, "arabic": ARABIC_LANGUAGES}
DETECTOR_SCRIPTS = LATIN_LANGUAGES | CYRILLIC_LANGUAGES | ARABIC_LANGUAGES | {"ja", "ko", "zh-cn", "zh-tw"}


def technical_word(word):
    """Identify acronym and mixed-case name tokens within Latin fragments."""
    if not word.isascii():
        return False
    if word.isupper():
        return len(word) > 1 and word.casefold() not in ENGLISH_WORDS
    return not word.islower() and not word.istitle()


def lexical_language(script, words):
    if not 2 <= len(words) <= 12:
        return None
    allowed = SCRIPT_LANGUAGES.get(script, ())
    tokens = {word.casefold() for word in words}
    weights = sorted(
        ((len(tokens & signature), code) for code, signature in SIGNATURES.items() if code in allowed),
        reverse=True,
    )
    if weights:
        hits, code = weights[0]
        if hits >= 2 and hits * 3 >= len(tokens) and (len(weights) == 1 or hits > weights[1][0]):
            return code
    if script == "latin":
        known = sum(word.casefold() in ENGLISH_WORDS for word in words)
        # A repeated word or a couple of shared function words are weak evidence.
        if known * 3 >= len(words) * 2 and len(tokens & ENGLISH_WORDS) >= 2:
            if tokens & ENGLISH_CONTENT_WORDS or len(tokens & ENGLISH_FUNCTION_WORDS) >= 3:
                return "en"
    return None


def script_supports(script, code):
    return code in SCRIPT_LANGUAGES[script] if script in SCRIPT_LANGUAGES else code not in DETECTOR_SCRIPTS
