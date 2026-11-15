from app.tokenizer import singular, split_words, tokenize


def test_split_words_lowercases_and_removes_punctuation():
    assert split_words("Part B, Drugs?") == ["part","b","drugs"]


def test_same_words_match_regardless_of_case():
    assert tokenize("72 hours") == tokenize("72 Hours")


def test_stopwords_are_removed():
    assert tokenize("the plan and the drug") == ["plan" ,"drug"]

def test_singular_handles_plurals():
    assert singular("hours") == "hour"
    assert singular("policies") == "policy"


def test_singular_leaves_ss_us_is_alone():
    assert singular("process") == "process"
    assert singular("status") == "status"
