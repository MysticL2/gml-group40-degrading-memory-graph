"""Every setting of the graph in one place. Change a value here and re-run."""

SEED = 0  # for anything random (the review sample, the picture layout)

# conversation links
CONV_WINDOW = 3

# topic links
TOPIC_MODEL = "all-MiniLM-L6-v2"
TOPIC_K = 3
TOPIC_MIN = 0.5  # lowest similarity that still counts as a link

# term links: memories that share a named entity or a concept (a noun)
SPACY_MODEL = "en_core_web_trf"  # or "en_core_web_sm" (small, less accurate); everyone must use the same one
ENTITY_LABELS = ["PERSON", "GPE", "LOC", "FAC", "ORG", "EVENT", "WORK_OF_ART", "PRODUCT"]
INCLUDE_NORP = False  # nationalities and similar groups ("Japanese")
EXCLUDE_SPEAKER_NAMES = True  # the two speakers' own names are never entities
ENTITY_MAX_PERCENT = 25  # ignore an entity found in more than this share of a speaker's memories
CONCEPT_MIN_COUNT = 2  # a concept must appear in at least this many memories
CONCEPT_MAX_PERCENT = 10  # ... and in at most this share of them ("X")
MAX_GROUP_SIZE = 12  # skip a term found in more than this many memories; None = no cap
# Two memories that share only ONE concept are linked only if their topic similarity is at least this.
# Sharing a named entity, or 2 or more terms, is enough on its own. Why 0.4: it has to stay below
# TOPIC_MIN (0.5), or the rule only repeats the topic links (see outputs/term_report/options_*.md).
# Picked from a small sample, not tuned. None = no check.
TERM_SIMILAR_MIN = 0.4

CONCEPT_STOPLIST = {
    "thing", "day", "time", "way", "lot", "year", "week", "month", "people", "person", "something",
    "kind", "type", "place", "one", "other", "anything", "everything", "nothing", "someone", "anyone",
    "everyone", "stuff", "bit", "part", "sort", "couple", "bunch", "number", "while", "moment",
    "hour", "minute", "today", "tonight", "tomorrow", "yesterday", "weekend", "morning",
    "afternoon", "evening", "night",
}
# never an entity or a concept, whatever the model says
CALENDAR_WORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
}

# old capitalised-word entity rule: kept only for the comparison in the term report
OLD_ENTITY_MAX_SHARE = 0.25
OLD_NOT_NAMES = {"The", "She", "Her", "His", "They", "Their", "This", "That", "After", "When"}
