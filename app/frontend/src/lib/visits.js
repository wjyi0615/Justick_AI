// Visit counts at GoatCounter: the page, where the visitor came from, the browser and the country.
// No cookies. CODE is the part before .goatcounter.com; empty means nothing is loaded or sent.
const CODE = 'justick';

let loading;

function load() {
  window.goatcounter = { no_onload: true };
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.async = true;
    script.src = 'https://gc.zgo.at/count.v5.js';
    script.integrity = 'sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ';
    script.crossOrigin = 'anonymous';
    script.dataset.goatcounter = `https://${CODE}.goatcounter.com/count`;
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
}

// The app changes pages without reloading, so each one is counted here. Only the first has an
// outside referrer: the browser keeps reporting it for every page after.
export function countVisit(path) {
  if (!CODE) return;
  const first = !loading;
  loading ??= load();
  loading.then(() => window.goatcounter.count({ path, title: path, ...(first ? {} : { referrer: '' }) }))
    .catch(() => {});  // An ad blocker stops the script; the site works without it.
}
