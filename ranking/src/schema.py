"""Feature contract used by the frozen estimators, in training order."""

NAMES = """
views favorites last_age first_age item_views item_favorites item_messages
item_last_age item_first_age events_day popularity contact_rate favorite_rate trend
same_location location_count covisit transition similarity neighbor_sum neighbor_messages
fusion activity anchor_age anchor_delta regional_rr local_rr personal_rr anchor_rr
seeds_rr als_rr item2vec_rr als_score item2vec_score position favorite_age view_age
next_gap longest_gap sessions views_after_favorite last_session_events last_day_events
last_type messages_since viewed_after_anchor last_event_item recent_location
events_hour events_six_hours messages_day favorites_day last_contact_age recent_fraction
day_contact_rate time_to_last_action
""".split()
assert len(set(NAMES)) == len(NAMES) == 56

PROFILE = (
    "session_size",
    "recent_unique",
    "views",
    "repeat_ratio",
    "favorite_ratio",
    "contact_ratio",
    "unique_items",
)


def columns(names):
    return [NAMES.index(key) for key in names.split()]
