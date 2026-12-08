// imgdiff A.png B.png [diff.png]: how far two pictures of the same size differ. Prints the share
// of pixels where any channel differs by more than 8 (of 255), the mean difference per channel
// over the whole picture, the largest difference, and the box around the changed pixels. With a
// third name it writes a picture of the changes: B dimmed, changed pixels in magenta.
//
//   swiftc -O imgdiff.swift -o imgdiff
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

func load(_ path: String) -> (Int, Int, [UInt8]) {
	guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
	      let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
		FileHandle.standardError.write("can't read \(path)\n".data(using: .utf8)!)
		exit(1)
	}
	let w = img.width, h = img.height
	var px = [UInt8](repeating: 0, count: w * h * 4)
	let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
	                    space: CGColorSpaceCreateDeviceRGB(),
	                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
	ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
	return (w, h, px)
}

let args = CommandLine.arguments
guard args.count >= 3 else { print("imgdiff A.png B.png [diff.png]"); exit(2) }
let (w, h, a) = load(args[1])
let (w2, h2, b) = load(args[2])
guard w == w2 && h == h2 else { print("sizes differ: \(w)x\(h) and \(w2)x\(h2)"); exit(1) }

var changed = 0, maxd = 0, sum = 0
var x0 = w, y0 = h, x1 = -1, y1 = -1
var out = [UInt8](repeating: 0, count: w * h * 4)
for y in 0..<h {
	for x in 0..<w {
		let i = (y * w + x) * 4
		var m = 0
		for c in 0..<3 {
			let d = abs(Int(a[i + c]) - Int(b[i + c]))
			sum += d
			if d > m { m = d }
		}
		if m > maxd { maxd = m }
		if m > 8 {
			changed += 1
			x0 = min(x0, x); y0 = min(y0, y); x1 = max(x1, x); y1 = max(y1, y)
			out[i] = 255; out[i + 1] = 0; out[i + 2] = 255
		} else {
			for c in 0..<3 { out[i + c] = b[i + c] / 3 }
		}
		out[i + 3] = 255
	}
}
let share = 100.0 * Double(changed) / Double(w * h)
let mean = Double(sum) / Double(w * h * 3)
let box = changed > 0 ? "box \(x0),\(y0) to \(x1),\(y1)" : "no box"
print(String(format: "changed %.3f%% (%d px), mean %.3f, max %d, ", share, changed, mean, maxd) + box)

if args.count > 3 {
	let ctx = CGContext(data: &out, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
	                    space: CGColorSpaceCreateDeviceRGB(),
	                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
	let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[3]) as CFURL,
	                                           UTType.png.identifier as CFString, 1, nil)!
	CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
	CGImageDestinationFinalize(dest)
}
