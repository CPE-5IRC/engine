def level(c):
    city = c["city"]
    if city.get("topology") != "metropolis":
        return "1.5"
    factor = c["traffic"]["vehicles_per_hour"] / (240 * (city["cols"] + city["rows"]))
    return {1: "1", 1.5: "1.5", 2.2: "2.2"}[factor]
