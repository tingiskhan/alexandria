"""Turn a search query into the text `websearch_to_tsquery` gets, so natural-language questions match by keywords.

Chunks are indexed with the `simple` text-search configuration, which keeps every word, and `websearch_to_tsquery`
ANDs the words it is given. A question such as "how do I tell if my Sharpe ratio is real" would then only match a
chunk containing all ten words, so the full-text list was usually empty. A query written without websearch syntax is
therefore reduced to its content words, ORed together; `ts_rank_cd` still ranks chunks with more of them, closer
together, higher. A query that uses the syntax (a "quoted phrase" or an -excluded word) is passed on unchanged.
"""

import re

# Words too common to say anything about a passage: English and Swedish, lowercase.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been before being below between
    both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from
    further had hadn't has hasn't have haven't having he her here hers herself him himself his how i i'm if in into is
    isn't it it's its itself just let's me more most my myself no nor not of off on once only or other ought our ours
    ourselves out over own same she should shouldn't so some such than that that's the their theirs them themselves
    then there there's these they this those through to too under until up very was wasn't we were weren't what what's
    when where which while who whom why will with won't would wouldn't you your yours yourself yourselves
    och det att i en jag hon som han på den med var sig för så till är men ett om hade de av icke mig du henne då sin
    nu har inte hans honom skulle hennes där min man ej vid kunde något från ut när efter upp vi dem vara vad över än
    dig kan sina här ha mot alla under någon eller allt mycket sedan ju denna själv detta åt utan varit hur ingen mitt
    ni bli blev oss din dessa några deras blir mina samma vilken er sådan vår blivit dess inom mellan sådant varför
    varje vilka ditt vem vilket sitta sådana vart dina vars vårt våra ert era vilkas
    """.split()  # noqa: SIM905 - one word list per language reads better than 250 quoted strings
)

# A double quote anywhere, or a word starting with "-", means the query uses websearch syntax on purpose.
_WEBSEARCH_SYNTAX = re.compile(r'"|(?:^|\s)-\w')
# Punctuation trimmed from each end of a word before it is checked against the stopwords.
_EDGE_PUNCTUATION = "?!.,;:()[]{}'`"


def fulltext_query(text: str) -> str:
    """Return the text to pass to `websearch_to_tsquery` for the search query `text`.

    Args:
        text: The query as the user or agent wrote it.

    Returns:
        `text` itself when it uses websearch syntax or has no content words; otherwise its content words (each
        longer than one character and not a stopword), deduplicated in order and joined with " or ".
    """
    if _WEBSEARCH_SYNTAX.search(text):
        return text
    words: list[str] = []
    for raw in text.split():
        word = raw.strip(_EDGE_PUNCTUATION).lower()
        if len(word) > 1 and word not in STOPWORDS and word not in words:
            words.append(word)
    return " or ".join(words) if words else text
