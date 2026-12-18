import ael

schema ResearchObservation[slug: str](ael.Measure):
    id = slug
    subtype = "research_observation"
    observed_on: str
    evidence: [str]
    limitation: str
    check:
        len(observed_on) == 10, "Record the observation date as YYYY-MM-DD"
        len(evidence) > 0, "Link the underlying result or run artifact"
        len(limitation.strip()) > 0, "Record what the observation leaves open"

schema ResearchPriorities[slug: str](ael.Decision):
    id = slug
    subtype = "research_priorities"
    as_of: str
    high_confidence: [str]
    medium_confidence: [str]
    low_confidence: [str]
    focus_order: [str]
    check:
        len(as_of) == 10, "Record the date of the assessment as YYYY-MM-DD"
        len(high_confidence) > 0 and len(medium_confidence) > 0 and len(low_confidence) > 0, "Describe each confidence level"
        len(focus_order) > 0, "Rank the current research questions"
