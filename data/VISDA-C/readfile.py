import os

folder = 'your_path/data/VISDA-C/VISDA'
domains = os.listdir(folder)
domains.sort()
class_file = open("your_path/data/VISDA-C/classname.txt", "r")
# reading the file
classes = class_file.read()
# replacing end splitting the text
# when newline ('\n') is seen.
class_order = classes.split("\n")
class_file.close()
domains = domains[1:]
# print(domains)
for d in range(len(domains)):
	dom = domains[d]
	if os.path.isdir(os.path.join(folder, dom)):
		dom_new = dom.replace(" ","_")
		print(dom, dom_new)
		os.rename(os.path.join(folder, dom), os.path.join(folder, dom_new))

		classes = os.listdir(os.path.join(folder, dom_new))
		# classes.sort()
		classes.remove("image_list.txt")
		f = open(dom_new + "_list.txt", "w")
		for c in range(len(classes)):
			# cla = classes[c]
			cla = class_order[c]
			cla_new = cla.replace(" ","_")
			print(cla, cla_new)
			os.rename(os.path.join(folder, dom_new, cla), os.path.join(folder, dom_new, cla_new))
			files = os.listdir(os.path.join(folder, dom_new, cla_new))
			files.sort()
			# print(files)
			for file in files:
				file_new = file.replace(" ","_")
				os.rename(os.path.join(folder, dom_new, cla_new, file), os.path.join(folder, dom_new, cla_new, file_new))
				print(file, file_new)
				print('{:} {:}'.format(os.path.join(folder, dom_new, cla_new, file_new), c))
				f.write('{:} {:}\n'.format(os.path.join(folder, dom_new, cla_new, file_new), c))
		f.close()