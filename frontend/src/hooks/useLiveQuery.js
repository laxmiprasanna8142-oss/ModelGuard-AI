import { useCallback, useEffect, useState } from "react";
import { extractApiError } from "../api/client";
import { useApp } from "../context/AppContext";

export function useLiveQuery(fetcher, deps = []) {
  const { viewMode, currentUser } = useApp();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const reload = useCallback(async () => {
    if (viewMode !== "live") return;
    setLoading(true);
    setError(null);
    try {
      const result = await fetcher();
      setData(result);
    } catch (err) {
      setError({
        status: err?.response?.status || 500,
        message: extractApiError(err, "Unable to fetch data from backend API."),
      });
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewMode, currentUser, ...deps]);

  useEffect(() => {
    reload();
  }, [reload]);

  return { data, loading, error, reload };
}
