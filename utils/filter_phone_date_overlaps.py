def filter_phone_date_overlaps(spans):
    dates = [s for s in spans if s['label'] == 'DATE_ISO' or s['label'] == 'DATE_US']
    phones = [s for s in spans if s['label'] == 'PHONE']

    filtered_phones = []
    for p in phones:
        overlap = False
        for d in dates:
            # Check overlap — more than zero or threshold characters overlap
            if not (p['end'] <= d['start'] or p['start'] >= d['end']):
                overlap = True
                break
        if not overlap:
            filtered_phones.append(p)
    # Return spans with all dates and filtered phones plus others
    return [s for s in spans if s['label'] not in ('PHONE')] + filtered_phones
