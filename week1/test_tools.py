from tools import get_ratios, get_price

print("TCS Ratios:")
print(get_ratios.invoke({"ticker": "TCS.NS"}))

print("\nInfosys Ratios:")
print(get_ratios.invoke({"ticker": "INFY.NS"}))

print("\nTCS Price:")
print(get_price.invoke({"ticker": "TCS.NS"}))