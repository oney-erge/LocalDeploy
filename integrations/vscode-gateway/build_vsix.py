"""Package the local VS Code starter without requiring npm dependencies."""
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile
from xml.sax.saxutils import escape

source = Path(__file__).resolve().parent
package = json.loads((source / "package.json").read_text(encoding="utf-8"))
destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "localdeploy-gateway.vsix"
identity = " ".join(f'{key}="{escape(str(value))}"' for key, value in {
    "Id": package["name"], "Version": package["version"], "Publisher": package["publisher"],
}.items())
manifest = f'''<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
<Metadata><Identity {identity} Language="en-US"/><DisplayName>{escape(package["displayName"])}</DisplayName>
<Description xml:space="preserve">{escape(package["description"])}</Description><Categories>Other</Categories>
<Properties><Property Id="Microsoft.VisualStudio.Code.Engine" Value="{escape(package["engines"]["vscode"])}"/>
<Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="ui"/>
<Property Id="Microsoft.VisualStudio.Code.ExecutesCode" Value="true"/></Properties></Metadata>
<Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation><Dependencies/>
<Assets><Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/></Assets></PackageManifest>'''
content_types = '''<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="json" ContentType="application/json"/>
<Default Extension="js" ContentType="application/javascript"/>
<Default Extension="svg" ContentType="image/svg+xml"/>
<Default Extension="vsixmanifest" ContentType="text/xml"/></Types>'''
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    archive.writestr("[Content_Types].xml", content_types)
    archive.writestr("extension.vsixmanifest", manifest)
    for filename in ("package.json", "extension.js", "kilo-view.svg"):
        archive.write(source / filename, f"extension/{filename}")
print(destination)
