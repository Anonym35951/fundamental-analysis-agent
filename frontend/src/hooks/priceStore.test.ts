import { describe, it, expect, vi, beforeEach } from "vitest";

// priceStore.ts läuft normalerweise im Browser (window/document fürs
// geteilte Tick-Intervall); hier reicht ein minimaler Stub, statt jsdom
// als Test-Dependency einzuführen.
vi.stubGlobal("window", {
  ...globalThis,
  setInterval: () => 1 as unknown as number,
  clearInterval: () => {},
});
vi.stubGlobal("document", {
  visibilityState: "visible",
  addEventListener: () => {},
  removeEventListener: () => {},
});

vi.mock("../api/marketData", () => ({
  getCurrentPrice: vi.fn(),
}));

import { getCurrentPrice } from "../api/marketData";
import { subscribePrice } from "./priceStore";

const mockedGetCurrentPrice = vi.mocked(getCurrentPrice);

beforeEach(() => {
  mockedGetCurrentPrice.mockReset();
  mockedGetCurrentPrice.mockImplementation(
    () => new Promise((resolve) => setTimeout(() => resolve({ symbol: "X", price: 100 }), 5))
  );
});

describe("subscribePrice under StrictMode-style double mount", () => {
  it("fetches only once when unsubscribe is immediately followed by a re-subscribe", async () => {
    const symbol = "STRICTMODE_TEST_AAPL";

    const unsubscribeFirstMount = subscribePrice(symbol, () => {});
    unsubscribeFirstMount();
    const unsubscribeSecondMount = subscribePrice(symbol, () => {});

    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(mockedGetCurrentPrice).toHaveBeenCalledTimes(1);
    unsubscribeSecondMount();
  });
});
