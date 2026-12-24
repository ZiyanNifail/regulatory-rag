// What RegRadar shows under a source title. Comment periods end by the clock in Washington.
const washington = new Intl.DateTimeFormat("sv-SE", { timeZone: "America/New_York", dateStyle: "short" });

export const details = (source, { date }) => [
  source.type,
  ...(source.agencies ?? []),
  source.published && `published ${date(source.published)}`,
  source.effective_on && `in force from ${date(source.effective_on)}`,
  source.comments_close_on && `comments ${source.comments_close_on < washington.format(new Date()) ? "closed" : "close"} ${date(source.comments_close_on)}`,
  source.other_dates && "more dates in the document",
];
