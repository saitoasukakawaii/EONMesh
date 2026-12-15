// MESH-18: exercise the actual EONSim importer and native METIS/HDF5 preparation.
#include "eonsim/mesh.hpp"
#include "eonsim/fsi_domains.hpp"
#include "eonsim/tet4.hpp"
#include "eonsim/boundary_geometry.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

using namespace eonsim;
using namespace std;

static void need(bool yes,const char* message) {
    if(!yes) throw runtime_error(message);
}
static void describe(const MeshPartition& mesh) {
    map<int,pair<size_t,double>> volumes,areas;
    for(const auto& cell:mesh.cells) {
        Tet4Topology::Nodal<Point> x;
        for(int i=0;i<4;++i) x[i]=mesh.nodes.at(cell.nodes[i]).position;
        auto& v=volumes[cell.physical_tag]; ++v.first; v.second+=tet4_geometry(x).volume;
    }
    auto facets=build_boundary_facets(mesh);
    for(size_t i=0;i<mesh.boundary.size();++i) {
        auto& a=areas[mesh.boundary[i].physical_tag]; ++a.first;
        a.second+=boundary_geometry(mesh,i,facets[i]).area;
    }
    cout<<"nodes "<<mesh.nodes.size()<<"\n";
    for(const auto& [tag,v]:volumes) cout<<"region "<<tag<<" "<<v.first<<" "<<v.second<<"\n";
    for(const auto& [tag,a]:areas) cout<<"patch "<<tag<<" "<<a.first<<" "<<a.second<<"\n";
}
static void check_parts(const MeshPartition& mesh,const filesystem::path& out,int ranks) {
    prepare_partitions(mesh,ranks,out);
    map<GlobalId,const Tet4*> source_cells;
    map<GlobalId,Point> source_nodes;
    map<GlobalId,const BoundaryTriangle*> source_faces;
    for(const auto& c:mesh.cells) source_cells.emplace(c.global_id,&c);
    for(const auto& n:mesh.nodes) source_nodes.emplace(n.global_id,n.position);
    for(const auto& f:mesh.boundary) source_faces.emplace(f.global_id,&f);
    set<GlobalId> seen_cells,owned_nodes,seen_faces;
    for(int rank=0;rank<ranks;++rank) {
        auto p=read_partition(out,rank,ranks);
        need(p.global_nodes==static_cast<GlobalId>(mesh.nodes.size()) &&
             p.global_cells==static_cast<GlobalId>(mesh.cells.size()),"wrong global counts");
        for(size_t i=0;i<p.nodes.size();++i) {
            const auto& n=p.nodes[i];
            need(source_nodes.at(n.global_id)==n.position,"changed partition node coordinate");
            if(i<p.owned_nodes) {
                need(p.owners.at(i)==rank,"wrong owned rank");
                need(owned_nodes.insert(n.global_id).second,"duplicate owned node");
            }
        }
        for(const auto& c:p.cells) {
            const auto& original=*source_cells.at(c.global_id);
            need(seen_cells.insert(c.global_id).second,"duplicate cell ownership");
            need(c.physical_tag==original.physical_tag,"changed region");
            for(int i=0;i<4;++i)
                need(p.nodes.at(c.nodes[i]).global_id==mesh.nodes.at(original.nodes[i]).global_id,
                     "changed cell connectivity");
        }
        for(const auto& f:p.boundary) {
            const auto& original=*source_faces.at(f.global_id);
            need(seen_faces.insert(f.global_id).second,"duplicate boundary face");
            need(f.physical_tag==original.physical_tag,"changed patch");
            for(int i=0;i<3;++i)
                need(p.nodes.at(f.nodes[i]).global_id==mesh.nodes.at(original.nodes[i]).global_id,
                     "changed boundary connectivity");
        }
    }
    need(seen_cells.size()==source_cells.size(),"lost cells");
    need(owned_nodes.size()==source_nodes.size(),"lost owned nodes");
    need(seen_faces.size()==source_faces.size(),"lost faces");
    cout<<"partition "<<ranks<<" "<<seen_cells.size()<<" "<<owned_nodes.size()<<" "<<seen_faces.size()<<"\n";
}
#ifdef EONMESH_MEMORY_BRIDGE
#include "eonmesh/eonsim.hpp"
// Route real single-domain fixtures through the in-memory bridge before
// checking independent measures and partitioning in the downstream library.
static MeshPartition bridge(const MeshPartition& input) {
    eonmesh::Mesh volume;
    map<eonmesh::Face,eonmesh::Id> tags;
    for(const auto& n:input.nodes) volume.points.push_back(n.position);
    for(const auto& c:input.cells) {
        auto v=c.nodes;
        volume.cells.push_back({v[0],v[1],v[2],v[3]});
        volume.regions.push_back(c.physical_tag);
    }
    for(const auto& f:input.boundary) {
        auto v=f.nodes;
        need(tags.emplace(eonmesh::sorted(eonmesh::Face{v[0],v[1],v[2]}),f.physical_tag).second,
             "duplicate input patch");
    }
    auto result=eonmesh::to_eonsim(volume,tags);
    need(result.owned_nodes==input.nodes.size() && result.cells.size()==input.cells.size() &&
         result.boundary.size()==input.boundary.size(),"bridge counts");
    for(size_t i=0;i<input.cells.size();++i)
        need(result.cells[i].nodes==input.cells[i].nodes &&
             result.cells[i].physical_tag==input.cells[i].physical_tag,"bridge cell");
    return result;
}
#endif
int main(int argc,char** argv) {
    try {
        need(argc>=4,"usage: reader cfd|solid|fsi BUNDLE PARTITION_DIRECTORY [PRESSURE_TAG ...]");
        const string mode=argv[1]; const filesystem::path root=argv[2],out=argv[3];
        MeshPartition mesh;
        if(mode=="fsi") {
            FsiDomains cfg;
            cfg.solid_mesh=root/"solid.msh"; cfg.fluid_region=10; cfg.solid_region=20;
            cfg.fluid_interface=3; cfg.solid_interface=13; cfg.match_tolerance=1e-10;
            for(int i=4;i<argc;++i) cfg.pressure_tags.push_back(stoi(argv[i]));
            mesh=read_fsi_domains(root/"fluid.msh",cfg);
        } else {
            need(mode=="cfd"||mode=="solid","unknown mode");
            mesh=read_gmsh22(root/(mode=="solid"?"solid.msh":"fluid.msh"));
#ifdef EONMESH_MEMORY_BRIDGE
            mesh=bridge(mesh);
#else
            initialize_serial_partition(mesh);
#endif
        }
        cout<<setprecision(17);
        describe(mesh);
        if(mode!="solid") for(int ranks:{1,2,4})
            check_parts(mesh,out/("rank-"+to_string(ranks)),ranks);
        return 0;
    } catch(const exception& e) { cerr<<e.what()<<"\n"; return 1; }
}
