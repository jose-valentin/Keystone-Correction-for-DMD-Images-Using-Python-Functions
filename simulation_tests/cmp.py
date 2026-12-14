import json,sys
a=json.load(open(sys.argv[1]))["results"]; b=json.load(open(sys.argv[2]))["results"]
print("%-14s | %-34s | %-34s"%("condition","MARKER  (ok/wrong/none)","WHITE  (ok/wrong/none)"))
for k in a:
    f=lambda d:"%2d/%2d/%2d"%(d["ok"],d["wrong"],d["none"])
    print("%-14s | %s -> %s | %s -> %s"%(k,f(a[k]["marker"]),f(b[k]["marker"]),f(a[k]["white"]),f(b[k]["white"])))
