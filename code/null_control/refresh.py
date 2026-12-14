"""READ-ONLY snapshot of ibm_aachen (target + properties date) and of service.usage() on ibm-account.
-> data/target_ibm_aachen.pkl, data/target_ibm_aachen.meta.json, logs/refresh.log. Submits nothing; never prints
credentials (only usage numbers)."""
import datetime as dt, pickle
from common import DANE, LOGI, INSTANCE, BACKEND, atomic_json, log_to

log = log_to(LOGI / "refresh.log")


def main():
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService(name=INSTANCE)
    b = svc.backend(BACKEND)
    pickle.dump(b.target, open(DANE / "target_ibm_aachen.pkl", "wb"))
    u = svc.usage()
    meta = dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(), backend=BACKEND, read_instance=INSTANCE,
                last_update_date=str(b.properties().last_update_date),
                usage={k: v for k, v in u.items() if k in ("usage_consumed_seconds", "usage_limit_seconds",
                                                           "usage_remaining_seconds", "period_start", "period_end")})
    atomic_json(DANE / "target_ibm_aachen.meta.json", meta)
    log(f"snapshot {BACKEND} (calibration {meta['last_update_date']}); usage [{INSTANCE}]: used "
        f"{u.get('usage_consumed_seconds')} s, limit {u.get('usage_limit_seconds')} s, remaining "
        f"{u.get('usage_remaining_seconds')} s")


if __name__ == "__main__":
    main()
