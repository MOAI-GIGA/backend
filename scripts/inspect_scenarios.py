from giga_priority.scenarios import generate_priority_scenarios

scenarios = generate_priority_scenarios(
    include_all_medium_internal=True,
    allow_all_low_others=True,
    include_full_full_balanced=True,
)

print("N escenarios:", len(scenarios))
for s in scenarios[:10]:
    print(s["scenario_name"])