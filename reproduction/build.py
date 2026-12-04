import pathlib

import numpy as np
import pandas as pd

from source_io import fetch


TARGET = 'adopted_within_90d'
ID_COL = 'animal_id'
TIME_COL = 'intake_datetime'
FEATURES = [
    'animal_type',
    'sex_upon_intake',
    'age_months_at_intake',
    'breed_group',
    'color_group',
    'intake_type',
    'intake_condition',
    'has_name',
    'intake_month',
    'intake_day_of_week',
    'intake_hour',
]
OUT_COLUMNS = [ID_COL, TIME_COL] + FEATURES + [TARGET]

INTAKE_URL = 'https://data.austintexas.gov/api/views/wter-evkm/rows.csv?accessType=DOWNLOAD'
OUTCOME_URL = 'https://data.austintexas.gov/api/views/9t4d-g238/rows.csv?accessType=DOWNLOAD'

START = pd.Timestamp('2013-10-01 00:00:00')
TRAIN_END = pd.Timestamp('2019-01-01 00:00:00')
EVAL_END = pd.Timestamp('2022-01-01 00:00:00')
ELIGIBLE_END = pd.Timestamp('2025-02-05 00:00:00')
WINDOW_LIMIT = pd.Timestamp('2025-05-06 00:00:00')
HORIZON_DAYS = 90
HORIZON = pd.Timedelta(days=HORIZON_DAYS)

ADOPTION_TYPE = 'adoption'
NON_ADOPTION_TYPES = (
    'transfer',
    'return to owner',
    'euthanasia',
    'died',
    'disposal',
    'rto-adopt',
    'relocate',
    'missing',
    'lost',
    'stolen',
)
KNOWN_TYPES = set(NON_ADOPTION_TYPES) | {ADOPTION_TYPE}
UNTYPED_OUTCOME_TOKENS = ('', 'nan', 'none')

INTAKE_TYPE_MAP = {
    'stray': 'Stray',
    'owner surrender': 'Owner Surrender',
    'public assist': 'Public Assist',
    'wildlife': 'Wildlife',
    'abandoned': 'Abandoned',
    'euthanasia request': 'Euthanasia Request',
}

CONDITION_MAP = {
    'normal': 'Normal',
    'aged': 'Aged',
    'sick': 'Sick',
    'injured': 'Injured',
    'feral': 'Feral',
    'other': 'Other',
    'behavior': 'Behavior',
    'medical': 'Medical',
    'nursing': 'Nursing',
    'pregnant': 'Pregnant',
    'fractious': 'Fractious',
    'fair': 'Fair',
    'poor': 'Poor',
    'critical': 'Critical',
    'moderate': 'Moderate',
}

BREED_GROUPS = (
    ('Retriever', ('retriever', 'labrador', 'golden')),
    ('Shepherd', ('shepherd', 'malinois')),
    ('Pit Bull', ('pit bull', 'pitbull', 'staffordshire')),
    ('Terrier', ('terrier',)),
    ('Chihuahua', ('chihuahua',)),
    ('Poodle', ('poodle', 'doodle')),
    ('Hound', ('hound', 'beagle', 'dachshund', 'basset')),
    ('Boxer', ('boxer',)),
    ('Rottweiler', ('rottweiler', 'rott')),
    ('Husky', ('husky', 'malamute')),
    ('Collie', ('collie', 'sheltie')),
    ('Spaniel', ('spaniel',)),
    ('Pug', ('pug',)),
    ('Corgi', ('corgi',)),
    ('Mastiff', ('mastiff', 'bulldog')),
    ('Shih Tzu', ('shih tzu', 'shih')),
    ('Domestic Shorthair', ('domestic shorthair', 'domestic short hair', 'dsh')),
    ('Domestic Mediumhair', ('domestic mediumhair', 'domestic medium hair', 'dmh')),
    ('Domestic Longhair', ('domestic longhair', 'domestic long hair', 'dlh')),
    ('Siamese', ('siamese',)),
    ('Tabby', ('tabby',)),
    ('Calico', ('calico',)),
    ('Persian', ('persian',)),
)

COLOR_TOKENS = (
    ('Black', ('black',)),
    ('White', ('white',)),
    ('Brown', ('brown', 'chocolate')),
    ('Gray', ('gray', 'grey')),
    ('Tan', ('tan', 'fawn')),
    ('Orange', ('orange',)),
    ('Cream', ('cream',)),
    ('Red', ('red',)),
    ('Blue', ('blue',)),
    ('Gold', ('gold', 'golden')),
    ('Silver', ('silver',)),
    ('Yellow', ('yellow',)),
    ('Sable', ('sable',)),
    ('Tricolor', ('tricolor', 'tri color')),
)


def _text(value):
    return str(value)


def _fail(message):
    body = _text(message)
    if len(body) > 4000:
        body = body[:4000]
    raise AssertionError(body)


def _norm_key(value):
    return ''.join(ch for ch in _text(value).lower() if ch.isalnum())


def _drop_timezone(parsed):
    if not isinstance(parsed, pd.Series):
        return parsed
    if parsed.dtype == object:
        cleaned = []
        for value in parsed:
            if value is None:
                cleaned.append(pd.NaT)
                continue
            try:
                stamp = pd.Timestamp(value)
            except (TypeError, ValueError):
                cleaned.append(pd.NaT)
                continue
            if pd.isna(stamp):
                cleaned.append(pd.NaT)
            elif stamp.tzinfo is not None:
                cleaned.append(stamp.tz_localize(None))
            else:
                cleaned.append(stamp)
        return pd.Series(pd.to_datetime(cleaned), index=parsed.index)
    if getattr(parsed.dt, 'tz', None) is not None:
        return parsed.dt.tz_localize(None)
    return parsed


def _parse_datetimes(values):
    try:
        parsed = pd.to_datetime(values, errors='coerce')
    except (TypeError, ValueError):
        parsed = pd.Series([pd.NaT] * len(values), index=values.index)
    parsed = _drop_timezone(parsed)
    missing = int(parsed.isna().sum())
    if missing > 0:
        retry = None
        try:
            retry = pd.to_datetime(values, errors='coerce', format='mixed')
        except (TypeError, ValueError):
            retry = None
        if retry is not None:
            retry = _drop_timezone(retry)
            retry_missing = int(retry.isna().sum())
            if retry_missing < missing:
                parsed = retry
                missing = retry_missing
    return parsed, missing


def _age_to_months(value):
    text = _text(value).strip().lower()
    if not text or text in {'nan', 'none', 'unknown'}:
        return np.nan
    total = 0.0
    found = False
    tokens = text.replace(',', ' ').split()
    index = 0
    while index < len(tokens):
        token = tokens[index].strip('.')
        number = None
        try:
            number = float(token)
        except ValueError:
            number = None
        if number is not None and index + 1 < len(tokens):
            unit = tokens[index + 1].strip('.,')
            if unit.startswith('year'):
                total += number * 12.0
                found = True
            elif unit.startswith('month'):
                total += number
                found = True
            elif unit.startswith('week'):
                total += number * 12.0 / 52.0
                found = True
            elif unit.startswith('day'):
                total += number * 12.0 / 365.25
                found = True
        index += 1
    if not found:
        return np.nan
    return round(total, 4)


def _sex(value):
    text = _text(value).strip().lower()
    if not text or text in {'nan', 'none', 'unknown'}:
        return 'Unknown'
    if 'spayed' in text and 'female' in text:
        return 'Spayed Female'
    if 'neutered' in text and 'male' in text:
        return 'Neutered Male'
    if 'female' in text:
        return 'Female'
    if 'male' in text:
        return 'Male'
    return 'Unknown'


def _breed_group(value):
    text = _text(value).strip().lower()
    if not text or text in {'nan', 'none', 'unknown'}:
        return 'Unknown'
    for name, needles in BREED_GROUPS:
        for needle in needles:
            if needle in text:
                return name
    return 'Other'


def _color_group(value):
    text = _text(value).strip().lower()
    if not text or text in {'nan', 'none', 'unknown'}:
        return 'Unknown'
    primary = text
    for separator in ['/', ',', '&', ' and ']:
        if separator in primary:
            primary = primary.split(separator)[0].strip()
    for name, needles in COLOR_TOKENS:
        for needle in needles:
            if needle in primary:
                return name
    for name, needles in COLOR_TOKENS:
        for needle in needles:
            if needle in text:
                return name
    return 'Other'


def _has_name(value):
    text = _text(value).strip().lower()
    if text in {'', 'nan', 'none', 'unknown'}:
        return 0
    return 1


def _read_table(path, aliases, label):
    head = pd.read_csv(path, nrows=0)
    headers = [str(column) for column in head.columns]
    normalized = {}
    for column in head.columns:
        normalized[_norm_key(column)] = column
    mapping = {}
    missing = []
    for key in aliases:
        found = None
        for option in aliases[key]:
            candidate = normalized.get(_norm_key(option))
            if candidate is not None:
                found = candidate
                break
        if found is None:
            missing.append(key)
        else:
            mapping[key] = found
    if missing:
        _fail(
            'field check failed for the ' + label + ' table; selected_csv_member '
            + _text(path.name) + '; observed_headers ' + _text(headers)
            + '; missing_names ' + _text(missing)
        )
    parts = []
    for chunk in pd.read_csv(
        path,
        usecols=list(mapping.values()),
        dtype=str,
        keep_default_na=False,
        chunksize=50000,
    ):
        renamed = chunk.rename(columns={value: key for key, value in mapping.items()})
        parts.append(renamed)
    if not parts:
        _fail(
            'read produced no chunks for the ' + label + ' table; selected_csv_member '
            + _text(path.name) + '; observed_headers ' + _text(headers)
        )
    frame = pd.concat(parts, ignore_index=True)
    if frame.empty:
        _fail(
            'read produced no rows for the ' + label + ' table; selected_csv_member '
            + _text(path.name) + '; observed_headers ' + _text(headers)
        )
    return frame, headers, mapping


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    checks = []

    intake_path = pathlib.Path(fetch(INTAKE_URL, cache, 'austin_animal_intakes.csv'))
    outcome_path = pathlib.Path(fetch(OUTCOME_URL, cache, 'austin_animal_outcomes.csv'))

    intake_aliases = {
        'animal_id': ['Animal ID', 'animal_id'],
        'intake_datetime': ['DateTime', 'intake_datetime'],
        'name': ['Name', 'name'],
        'animal_type': ['Animal Type', 'animal_type'],
        'sex_upon_intake': ['Sex upon Intake', 'sex_upon_intake'],
        'age_upon_intake': ['Age upon Intake', 'age_upon_intake'],
        'breed': ['Breed', 'breed'],
        'color': ['Color', 'color'],
        'intake_type': ['Intake Type', 'intake_type'],
        'intake_condition': ['Intake Condition', 'intake_condition'],
    }
    outcome_aliases = {
        'animal_id': ['Animal ID', 'animal_id'],
        'outcome_datetime': ['DateTime', 'outcome_datetime'],
        'outcome_type': ['Outcome Type', 'outcome_type'],
    }

    intakes, intake_headers, intake_mapping = _read_table(
        intake_path, intake_aliases, 'intakes'
    )
    outcomes, outcome_headers, outcome_mapping = _read_table(
        outcome_path, outcome_aliases, 'outcomes'
    )

    intakes['_intake_order'] = np.arange(len(intakes), dtype=np.int64)
    intakes['animal_id'] = intakes['animal_id'].astype(str).str.strip()
    intakes['animal_type_norm'] = intakes['animal_type'].astype(str).str.strip().str.title()
    intake_dt, unparsed_intake_rows = _parse_datetimes(intakes[TIME_COL])
    intakes['_intake_dt'] = intake_dt

    empty_id_rows = int((intakes['animal_id'] == '').sum())
    if empty_id_rows > 0:
        _fail(
            'intake join key check failed; selected_csv_member '
            + _text(intake_path.name)
            + '; empty_animal_id_rows ' + _text(empty_id_rows)
            + '; observed_headers ' + _text(intake_headers)
        )

    undated_intake_ids = set(
        intakes.loc[intakes['_intake_dt'].isna(), 'animal_id'].tolist()
    )
    undated_intake_animals = int(len(undated_intake_ids))

    dated = intakes[intakes['_intake_dt'].notna()].copy()
    dated[TIME_COL] = dated['_intake_dt']
    dated = dated.sort_values(
        ['animal_id', TIME_COL, '_intake_order'], kind='mergesort'
    )
    first_all = dated.drop_duplicates('animal_id', keep='first').copy()
    withheld_intake_animals = int(
        first_all['animal_id'].isin(undated_intake_ids).sum()
    )
    first_all = first_all[~first_all['animal_id'].isin(undated_intake_ids)].copy()

    species_ok = first_all['animal_type_norm'].isin(['Dog', 'Cat'])
    excluded_species = int((~species_ok).sum())
    species_rows = first_all[species_ok].copy()

    in_window = (species_rows[TIME_COL] >= START) & (species_rows[TIME_COL] < ELIGIBLE_END)
    excluded_window = int((~in_window).sum())
    excluded_late = int((species_rows[TIME_COL] >= ELIGIBLE_END).sum())
    first = species_rows[in_window].copy()

    if first.empty:
        _fail(
            'eligible population check failed; selected_csv_member '
            + _text(intake_path.name)
            + '; no first Dog or Cat intake lies inside the frozen window'
            + '; observed_headers ' + _text(intake_headers)
        )

    first['_window_end'] = first[TIME_COL] + HORIZON
    incomplete_window = first[first['_window_end'] >= WINDOW_LIMIT]
    if len(incomplete_window) > 0:
        _fail(
            'window completeness check failed; selected_csv_member '
            + _text(intake_path.name)
            + '; rows_with_incomplete_window ' + _text(len(incomplete_window))
            + '; latest_window_end ' + _text(incomplete_window['_window_end'].max())
            + '; required_boundary ' + _text(WINDOW_LIMIT.isoformat())
        )

    outcomes['_outcome_order'] = np.arange(len(outcomes), dtype=np.int64)
    outcomes['animal_id'] = outcomes['animal_id'].astype(str).str.strip()
    outcome_dt, total_unparsed_outcome_rows = _parse_datetimes(
        outcomes['outcome_datetime']
    )
    outcomes['_outcome_dt'] = outcome_dt
    outcomes['outcome_type_norm'] = outcomes['outcome_type'].astype(str).str.strip()
    outcomes['outcome_type_key'] = outcomes['outcome_type_norm'].str.lower()
    outcomes['_type_untyped'] = outcomes['outcome_type_key'].isin(
        list(UNTYPED_OUTCOME_TOKENS)
    )

    untyped_outcome_rows = int(outcomes['_type_untyped'].sum())
    typed_outcomes = outcomes[~outcomes['_type_untyped']].copy()
    if typed_outcomes.empty:
        _fail(
            'outcome typing check produced no usable disposition rows; selected_csv_member '
            + _text(outcome_path.name)
            + '; untyped_outcome_rows ' + _text(untyped_outcome_rows)
            + '; observed_headers ' + _text(outcome_headers)
        )
    unparsed_outcome_rows = int(typed_outcomes['_outcome_dt'].isna().sum())

    undated_outcome_ids = set(
        typed_outcomes.loc[typed_outcomes['_outcome_dt'].isna(), 'animal_id'].tolist()
    )
    undated_outcome_animals = int(len(undated_outcome_ids))
    withheld_outcome_animals = int(first['animal_id'].isin(undated_outcome_ids).sum())
    if withheld_outcome_animals > 0:
        first = first[~first['animal_id'].isin(undated_outcome_ids)].copy()
    if first.empty:
        _fail(
            'population check failed after withholding animals with undated outcome rows; selected_csv_member '
            + _text(outcome_path.name)
            + '; animals_withheld_for_undated_outcome ' + _text(withheld_outcome_animals)
        )

    outcome_cols = [
        'animal_id',
        '_outcome_dt',
        'outcome_type_norm',
        'outcome_type_key',
        '_outcome_order',
    ]
    candidates = first.merge(
        typed_outcomes[outcome_cols], on='animal_id', how='left', sort=False
    )
    candidates['_in_window'] = (
        candidates['_outcome_dt'].notna()
        & (candidates['_outcome_dt'] >= candidates[TIME_COL])
        & (candidates['_outcome_dt'] <= candidates['_window_end'])
    )
    hits = candidates[candidates['_in_window']].copy()
    hits = hits.sort_values(
        ['animal_id', '_outcome_dt', '_outcome_order'], kind='mergesort'
    )
    first_hit = hits.drop_duplicates('animal_id', keep='first').copy()
    first_hit = first_hit[
        ['animal_id', '_outcome_dt', 'outcome_type_norm', 'outcome_type_key']
    ].rename(columns={'_outcome_dt': 'first_outcome_datetime'})

    frame = first.merge(first_hit, on='animal_id', how='left', sort=False)

    if frame.empty:
        _fail('population check failed; the constructed frame contains no rows')

    shipped_undated_intake_animals = int(frame['animal_id'].isin(undated_intake_ids).sum())
    shipped_undated_outcome_animals = int(frame['animal_id'].isin(undated_outcome_ids).sum())

    joined_count = int(frame['first_outcome_datetime'].notna().sum())
    join_rate = float(joined_count) / float(len(frame))

    unknown_mask = frame['first_outcome_datetime'].notna() & (
        ~frame['outcome_type_key'].isin(KNOWN_TYPES)
    )
    unknown_count = int(unknown_mask.sum())
    if unknown_count > 0:
        distinct_unknown = sorted(
            set(
                _text(value)
                for value in frame.loc[unknown_mask, 'outcome_type_key'].tolist()
            )
        )
        examples = frame.loc[
            unknown_mask, ['animal_id', 'outcome_type_norm', 'first_outcome_datetime']
        ].head(10).to_dict('records')
        _fail(
            'unknown outcome type check failed for earliest in-window outcomes'
            + '; selected_csv_member ' + _text(outcome_path.name)
            + '; unknown_rows ' + _text(unknown_count)
            + '; distinct_values ' + _text(distinct_unknown)
            + '; examples ' + _text(examples)
            + '; observed_headers ' + _text(outcome_headers)
        )

    frame[TARGET] = (
        frame['first_outcome_datetime'].notna()
        & (frame['outcome_type_key'] == ADOPTION_TYPE)
    ).astype(np.int64)

    labeled_mask = frame['first_outcome_datetime'].notna()
    earliest_type_counts = {}
    if joined_count > 0:
        for key, count in frame.loc[labeled_mask, 'outcome_type_key'].value_counts().items():
            earliest_type_counts[_text(key)] = int(count)

    disposition_counts = {}
    for code in (
        'adoption',
        'transfer',
        'return to owner',
        'euthanasia',
        'died',
        'disposal',
        'rto-adopt',
        'relocate',
        'missing',
        'lost',
        'stolen',
    ):
        disposition_counts[code] = int((typed_outcomes['outcome_type_key'] == code).sum())

    untitled_dated = outcomes[outcomes['_type_untyped'] & outcomes['_outcome_dt'].notna()]
    untyped_animals_in_window = 0
    untyped_earliest_animals = 0
    if len(untitled_dated) > 0:
        probe = frame[['animal_id', TIME_COL, '_window_end']].merge(
            untitled_dated[['animal_id', '_outcome_dt']], on='animal_id', how='inner'
        )
        if len(probe) > 0:
            inside = (probe['_outcome_dt'] >= probe[TIME_COL]) & (
                probe['_outcome_dt'] <= probe['_window_end']
            )
            probe = probe.loc[inside, ['animal_id', '_outcome_dt']]
            untyped_animals_in_window = int(probe['animal_id'].nunique())
            if untyped_animals_in_window > 0:
                probe = probe.merge(
                    frame[['animal_id', 'first_outcome_datetime']],
                    on='animal_id',
                    how='left',
                )
                earlier = probe['first_outcome_datetime'].isna() | (
                    probe['_outcome_dt'] <= probe['first_outcome_datetime']
                )
                untyped_earliest_animals = int(
                    probe.loc[earlier, 'animal_id'].nunique()
                )

    shipped_untyped_disposition = int(
        (
            frame['first_outcome_datetime'].notna()
            & frame['outcome_type_key'].fillna('').str.strip().eq('')
        ).sum()
    )

    frame['animal_type'] = frame['animal_type_norm']
    frame['sex_upon_intake'] = frame['sex_upon_intake'].map(_sex)
    frame['age_months_at_intake'] = frame['age_upon_intake'].map(_age_to_months)
    frame['breed_group'] = frame['breed'].map(_breed_group)
    frame['color_group'] = frame['color'].map(_color_group)

    raw_intake_type = frame['intake_type'].astype(str).str.strip().str.lower()
    raw_condition = frame['intake_condition'].astype(str).str.strip().str.lower()
    unknown_intake_type = int((~raw_intake_type.isin(list(INTAKE_TYPE_MAP))).sum())
    unknown_condition = int((~raw_condition.isin(list(CONDITION_MAP))).sum())
    frame['intake_type'] = raw_intake_type.map(INTAKE_TYPE_MAP).fillna('Other')
    frame['intake_condition'] = raw_condition.map(CONDITION_MAP).fillna('Other')

    frame['has_name'] = frame['name'].map(_has_name).astype(np.int64)
    frame['intake_month'] = frame[TIME_COL].dt.month.astype(np.int64)
    frame['intake_day_of_week'] = frame[TIME_COL].dt.dayofweek.astype(np.int64)
    frame['intake_hour'] = frame[TIME_COL].dt.hour.astype(np.int64)

    split_specs = [
        ('train', START, TRAIN_END),
        ('eval', TRAIN_END, EVAL_END),
        ('holdout', EVAL_END, ELIGIBLE_END),
    ]
    split_frames = {}
    for split_name, split_start, split_end in split_specs:
        part = frame[
            (frame[TIME_COL] >= split_start) & (frame[TIME_COL] < split_end)
        ].copy()
        if part.empty:
            _fail('split population check failed; ' + split_name + ' split has no rows')
        split_frames[split_name] = part.sort_values(
            [TIME_COL, ID_COL], kind='mergesort'
        ).reset_index(drop=True)

    assigned_rows = int(sum(len(split_frames[name]) for name in split_frames))
    if assigned_rows != int(len(frame)):
        _fail(
            'split assignment check failed; rows outside every half-open split '
            + _text(int(len(frame)) - assigned_rows)
        )

    duplicate_ids = int(frame[ID_COL].duplicated().sum())
    label_values = sorted(int(value) for value in frame[TARGET].unique().tolist())
    positive_count = int(frame[TARGET].sum())

    raw_age = frame['age_upon_intake'].astype(str).str.strip().str.lower()
    blank_age_mask = raw_age.isin(['', 'nan', 'none', 'unknown'])
    blank_age_rows = int(blank_age_mask.sum())
    age_missing_ok = bool(frame.loc[blank_age_mask, 'age_months_at_intake'].isna().all())

    category_columns = [
        'animal_type',
        'sex_upon_intake',
        'breed_group',
        'color_group',
        'intake_type',
        'intake_condition',
    ]
    category_blanks = int(frame[category_columns].isna().sum().sum())

    latest_window_end = frame[TIME_COL].max() + HORIZON

    checks.append({
        'check': 'intake table exposes every required field name',
        'observed': sorted(intake_mapping.keys()),
        'expected': sorted(intake_aliases.keys()),
        'passed': bool(set(intake_aliases).issubset(set(intake_mapping.keys()))),
    })
    checks.append({
        'check': 'outcome table exposes every required field name',
        'observed': sorted(outcome_mapping.keys()),
        'expected': sorted(outcome_aliases.keys()),
        'passed': bool(set(outcome_aliases).issubset(set(outcome_mapping.keys()))),
    })
    checks.append({
        'check': 'intake export contains rows',
        'observed': int(len(intakes)),
        'expected': 'a positive row count from the published intake export',
        'passed': bool(int(len(intakes)) > 0),
    })
    checks.append({
        'check': 'outcome export contains rows',
        'observed': int(len(outcomes)),
        'expected': 'a positive row count from the published outcome export',
        'passed': bool(int(len(outcomes)) > 0),
    })
    checks.append({
        'check': 'intake animal identifier is nonempty on every row',
        'observed': empty_id_rows,
        'expected': 'zero rows with an empty animal identifier',
        'passed': bool(empty_id_rows == 0),
    })
    checks.append({
        'check': 'undated intake rows are withheld instead of being placed in a window',
        'observed': {
            'unparsed_intake_rows': unparsed_intake_rows,
            'undated_intake_animals': undated_intake_animals,
            'animals_withheld_for_undated_intake': withheld_intake_animals,
            'shipped_animals_with_undated_intake': shipped_undated_intake_animals,
            'shipped_rows_without_intake_datetime': int(frame[TIME_COL].isna().sum()),
        },
        'expected': 'no shipped row lacks a parsed intake datetime and no shipped animal retains an undated intake row; undated animals are counted and withheld',
        'passed': bool(
            int(frame[TIME_COL].isna().sum()) == 0
            and shipped_undated_intake_animals == 0
        ),
    })
    checks.append({
        'check': 'undated outcome rows are withheld instead of guessing a label',
        'observed': {
            'unparsed_outcome_rows_in_typed_records': unparsed_outcome_rows,
            'unparsed_outcome_rows_in_raw_export': total_unparsed_outcome_rows,
            'undated_outcome_animals': undated_outcome_animals,
            'animals_withheld_for_undated_outcome': withheld_outcome_animals,
            'shipped_animals_with_undated_outcome': shipped_undated_outcome_animals,
            'shipped_rows_without_first_outcome': int(len(frame) - joined_count),
        },
        'expected': 'animals whose disposition-bearing outcome rows cannot be dated are counted and withheld before labeling; no shipped animal retains an undated outcome row',
        'passed': bool(shipped_undated_outcome_animals == 0),
    })
    checks.append({
        'check': 'outcome records with an empty Outcome Type field carry no disposition and never supply a label',
        'observed': {
            'untyped_outcome_rows': untyped_outcome_rows,
            'shipped_animals_with_untyped_outcome_inside_window': untyped_animals_in_window,
            'shipped_animals_whose_earliest_window_record_is_untyped': untyped_earliest_animals,
            'shipped_rows_labeled_from_untyped_record': shipped_untyped_disposition,
        },
        'expected': 'untyped outcome records are counted, excluded from disposition assignment, and supply neither a positive nor a negative disposition',
        'passed': bool(shipped_untyped_disposition == 0),
    })
    checks.append({
        'check': 'included animals join at least one outcome inside their 90-day window',
        'observed': {
            'animals_with_in_window_outcome': joined_count,
            'included_animals': int(len(frame)),
            'join_rate': round(join_rate, 4),
        },
        'expected': 'a positive joined count and a join rate above the integrity floor of 0.10',
        'passed': bool(joined_count > 0 and join_rate > 0.10),
    })
    checks.append({
        'check': 'earliest in-window outcome type is an evidenced disposition for every labeled row',
        'observed': {
            'unknown_rows': unknown_count,
            'earliest_type_counts': earliest_type_counts,
        },
        'expected': 'every earliest in-window value is Adoption or one of the recorded non-adoption dispositions',
        'passed': bool(unknown_count == 0),
    })
    checks.append({
        'check': 'recorded disposition codes used by the label rule are enumerated in the outcome export',
        'observed': disposition_counts,
        'expected': 'Outcome Type is a single publisher field; Adoption is the only positive value and Transfer, Return to Owner, Euthanasia, Died, Disposal, Rto-Adopt, Relocate, Missing, Lost and Stolen are recorded non-adoption dispositions that may have zero rows in a given vintage',
        'passed': bool(disposition_counts['adoption'] > 0),
    })
    checks.append({
        'check': 'target column holds only binary values',
        'observed': label_values,
        'expected': [0, 1],
        'passed': bool(set(label_values).issubset({0, 1})),
    })
    checks.append({
        'check': 'target contains positive adoption events',
        'observed': positive_count,
        'expected': 'a positive count of adoptions inside the 90-day horizon',
        'passed': bool(positive_count > 0),
    })
    checks.append({
        'check': 'animal identifier is unique across the shipped population',
        'observed': duplicate_ids,
        'expected': 'zero duplicated animal identifiers',
        'passed': bool(duplicate_ids == 0),
    })
    checks.append({
        'check': 'every shipped row has a complete 90-day observation window',
        'observed': {
            'latest_window_end': _text(latest_window_end),
            'rows_with_incomplete_window': int(len(incomplete_window)),
        },
        'expected': 'window end strictly before the boundary ' + WINDOW_LIMIT.isoformat(),
        'passed': bool(latest_window_end < WINDOW_LIMIT),
    })
    checks.append({
        'check': 'first intakes of species other than Dog and Cat are counted and excluded',
        'observed': excluded_species,
        'expected': 'exclusion count recorded; shipped animal_type values are Dog or Cat',
        'passed': bool(frame['animal_type'].isin(['Dog', 'Cat']).all()),
    })
    checks.append({
        'check': 'first intakes outside the frozen observation window are counted and excluded',
        'observed': {
            'first_intakes_at_or_after_window_end': excluded_late,
            'first_intakes_outside_window_total': excluded_window,
        },
        'expected': 'exclusion counts recorded; shipped intake times lie inside the frozen window',
        'passed': bool(
            (frame[TIME_COL] >= START).all() and (frame[TIME_COL] < ELIGIBLE_END).all()
        ),
    })
    checks.append({
        'check': 'unrecognized intake_type values are grouped as Other rather than dropped',
        'observed': unknown_intake_type,
        'expected': 'a recorded count; every shipped row carries a nonempty intake_type',
        'passed': bool(int(frame['intake_type'].isna().sum()) == 0),
    })
    checks.append({
        'check': 'unrecognized intake_condition values are grouped as Other rather than dropped',
        'observed': unknown_condition,
        'expected': 'a recorded count; every shipped row carries a nonempty intake_condition',
        'passed': bool(int(frame['intake_condition'].isna().sum()) == 0),
    })
    checks.append({
        'check': 'shipped categorical features contain no blank cells',
        'observed': category_blanks,
        'expected': 'zero blank cells across the declared categorical features',
        'passed': bool(category_blanks == 0),
    })
    adoption_rows = int((typed_outcomes['outcome_type_key'] == ADOPTION_TYPE).sum())
    checks.append({
        'check': 'published outcome category Adoption appears in the outcome export',
        'observed': adoption_rows,
        'expected': 'a positive count, since Adoption is the largest recorded outcome category',
        'passed': bool(adoption_rows > 0),
    })
    stray_rows = int(
        (intakes['intake_type'].astype(str).str.strip().str.lower() == 'stray').sum()
    )
    checks.append({
        'check': 'published intake channel Stray appears in the intake export',
        'observed': stray_rows,
        'expected': 'a positive count, since Stray is the largest recorded intake channel',
        'passed': bool(stray_rows > 0),
    })
    horizon_seconds = int(HORIZON.total_seconds())
    checks.append({
        'check': 'the 90-day label horizon equals 7776000 seconds',
        'observed': horizon_seconds,
        'expected': 7776000,
        'passed': bool(horizon_seconds == 7776000),
        'kind': 'unit',
    })
    age_probe = _age_to_months('1 year')
    checks.append({
        'check': 'age parsing converts one year to twelve months',
        'observed': age_probe,
        'expected': 12.0,
        'passed': bool(age_probe == 12.0),
        'kind': 'unit',
    })
    checks.append({
        'check': 'blank or unparseable age stays missing instead of becoming zero',
        'observed': {
            'blank_age_rows': blank_age_rows,
            'blank_age_rows_left_missing': age_missing_ok,
        },
        'expected': 'every blank age remains blank in the shipped column',
        'passed': bool(age_missing_ok),
    })

    for split_name, split_start, split_end in split_specs:
        part = split_frames[split_name]
        part_min = part[TIME_COL].min()
        part_max = part[TIME_COL].max()
        inside = bool(part_min >= split_start and part_max < split_end)
        if not inside:
            _fail(
                'split boundary check failed for the ' + split_name + ' split'
                + '; observed_min ' + _text(part_min)
                + '; observed_max ' + _text(part_max)
                + '; expected_start ' + _text(split_start)
                + '; expected_end ' + _text(split_end)
            )
        checks.append({
            'check': split_name + ' split stays inside its half-open window',
            'observed': {
                'min_intake_datetime': part_min.isoformat(),
                'max_intake_datetime': part_max.isoformat(),
                'rows': int(len(part)),
            },
            'expected': 'from ' + split_start.isoformat() + ' up to but excluding ' + split_end.isoformat(),
            'passed': inside,
        })

    output_paths = {
        'train': output / 'public' / 'train.csv',
        'eval': output / 'public' / 'eval.csv',
        'holdout': output / 'private' / 'holdout.csv',
    }
    order = ['train', 'eval', 'holdout']
    for split_name in order:
        split_parts = split_frames[split_name].copy()
        split_parts[OUT_COLUMNS].to_csv(
            output_paths[split_name], index=False, date_format='%Y-%m-%dT%H:%M:%S'
        )

    observed_headers = {}
    for split_name in order:
        head = pd.read_csv(output_paths[split_name], nrows=0)
        observed_headers[split_name] = [str(column) for column in head.columns]

    headers_ok = bool(
        all(observed_headers[name] == OUT_COLUMNS for name in order)
    )
    if not headers_ok:
        _fail(
            'output header check failed; expected_columns ' + _text(OUT_COLUMNS)
            + '; observed_headers ' + _text(observed_headers)
        )
    checks.append({
        'check': 'all three output files share the identical declared column list',
        'observed': observed_headers,
        'expected': OUT_COLUMNS,
        'passed': headers_ok,
    })

    target_index = OUT_COLUMNS.index(TARGET)
    target_headers = {
        name: observed_headers[name][target_index] for name in order
    }
    target_header_ok = bool(
        all(target_headers[name] == TARGET for name in order)
    )
    if not target_header_ok:
        _fail(
            'target header check failed; declared_target ' + TARGET
            + '; observed_headers ' + _text(target_headers)
        )
    checks.append({
        'check': 'target header exactly equals the declared target name',
        'observed': target_headers,
        'expected': TARGET,
        'passed': target_header_ok,
    })

    split_sizes = {name: int(len(split_frames[name])) for name in order}
    checks.append({
        'check': 'all three splits are nonempty',
        'observed': split_sizes,
        'expected': 'a positive row count in train, eval and holdout',
        'passed': bool(all(split_sizes[name] > 0 for name in order)),
    })

    failed = [entry for entry in checks if not entry['passed']]
    if failed:
        _fail('source check failure; ' + _text(failed))
    return checks
