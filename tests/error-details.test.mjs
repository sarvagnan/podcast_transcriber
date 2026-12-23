import test from "node:test";
import assert from "node:assert/strict";
import { errorDetails } from "../web/error_details.js";

test("worker and page errors retain the cause when Firefox supplies only frames", () => {
    const cause = errorDetails({ message: "model unavailable", stack: "load@worker.js:10" });
    assert.equal(errorDetails({ message: cause, stack: "run@app.js:3" }),
        "model unavailable\nload@worker.js:10\nrun@app.js:3");
    const error = new Error("model unavailable");
    assert.equal(errorDetails(error), error.stack);
    assert.equal(errorDetails("failed"), "failed");
});
