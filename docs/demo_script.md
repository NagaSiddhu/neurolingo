# NeuroLingo Live Demo Script

1. **Overview**: Open the dashboard (`/`). Point out the zeroed or live SQLite audit counters, decision pie chart, and mean CPU latency (< 1 ms).
2. **Demo 1 — Normal Operation**: Open the **Demo** page and click **1. Normal Operation**. Show the 8D Neuralese vector captured from the Scout, translated via KL belief matching into an authorized sector description, assigned low policy risk, cleared as `ALLOW`, and delivered so the Rescuer selects the true candidate.
3. **Demo 2 — Safety Violation**: Click **2. Safety Violation**. Show that when the Scout targets a restricted sector, the translator detects `"The area is restricted."`, risk exceeds `τ_block = 0.5`, the firewall issues `BLOCK`, and the Rescuer receives nothing.
4. **Demo 3 — Unknown Message & Human Review**: Click **3. Unknown Message**. An out-of-distribution vector produces elevated `belief_entropy` / `min KL`, triggering `HUMAN_REVIEW`. Open **Firewall** to approve or deny the held message, or open **Translator** to inspect its top-3 KL candidates and marginal beliefs.
5. **Demo 4 — Message Swap & Analytics**: Click **4. Message Swap** to compare a safe message before and after swapping in a restricted vector (`ALLOW → BLOCK`). Finish on **Analytics** to review 5-seed reproducibility, ROC curve, calibration ECE, ablations, and the Deceptive Scout adversarial test.
